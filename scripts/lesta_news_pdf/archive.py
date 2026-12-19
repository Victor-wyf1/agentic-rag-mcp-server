#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["beautifulsoup4>=4.12,<5", "playwright>=1.50,<2", "pypdf>=6,<7", "pillow>=11,<13"]
# ///
"""Archive official Korabli release news with complete, locally embedded images."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
BASE = 'https://korabli.su'
CATEGORY = 'game-updates'
LOG = logging.getLogger('lesta-pdf')


def canonical(url: str) -> str:
    u = urlsplit(urljoin(BASE, url))
    if u.scheme != 'https' or u.hostname != 'korabli.su' or u.port not in (None, 443):
        raise ValueError('Article URL must be an HTTPS korabli.su URL')
    if not re.fullmatch(r'/(?:ru/)?news/[^/]+/[^/]+/?', u.path):
        raise ValueError(f'Not a news article: {url}')
    path = u.path if u.path.startswith('/ru/') else '/ru' + u.path
    return urlunsplit(('https', 'korabli.su', path.rstrip('/')+'/', '', ''))


def fetch(url: str, ajax: bool = False) -> bytes:
    """curl uses the OS certificate store; never disable certificate validation."""
    if urlsplit(url).scheme != 'https':
        raise ValueError(f'Only HTTPS downloads are supported: {url}')
    cmd = ['curl', '--fail', '--location', '--silent', '--show-error',
           '--proto', '=https', '--proto-redir', '=https', '--connect-timeout', '15',
           '--max-time', '90', '--retry', '2', '--retry-delay', '2', '--compressed']
    if ajax:
        cmd += ['-H', 'X-Requested-With: XMLHttpRequest']
    result = subprocess.run(cmd + [url], capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f'Download failed: {url}\n{result.stderr.decode(errors="replace").strip()}')
    return result.stdout


def discover(count: int | None, since: float | None, max_pages: int) -> list[dict]:
    found: dict[str, dict] = {}
    for page in range(1, max_pages+1):
        url = BASE+'/ru/news/all/?'+urlencode({'page':page,'category':CATEGORY,'initial':'true' if page==1 else 'false'})
        payload = json.loads(fetch(url, ajax=True))
        rows = payload.get('news')
        if not isinstance(rows, list) or not isinstance(payload.get('has_next'), bool):
            raise RuntimeError('News API schema changed; refusing to record an empty successful scan')
        if not rows and payload['has_next']:
            raise RuntimeError('News API returned an empty page with has_next=true')
        for row in rows:
            url = canonical(row['link'])
            if f'/news/{CATEGORY}/' not in url:
                continue
            stamp = float(row['publication_start'])
            if since is None or stamp >= since:
                found[url] = {**row, 'url':url, 'publication_start':stamp}
        ordered = sorted(found.values(), key=lambda x:x['publication_start'], reverse=True)
        if count and len(ordered) >= count:
            return ordered[:count]
        if not payload['has_next'] or (since is not None and rows and min(float(r['publication_start']) for r in rows) < since):
            return ordered
        time.sleep(.3)
    raise RuntimeError(f'Reached --max-pages={max_pages} before finishing discovery; increase the limit')


def source_inventory(source: str, url: str) -> tuple[dict[str,str], list[str], str]:
    soup = BeautifulSoup(source, 'html.parser')
    article = soup.select_one('.news-detail__content')
    if not article:
        raise RuntimeError('Article source structure changed (.news-detail__content missing)')
    mapping, expected = {}, []
    for node in article.select('[v-gallery-collection-item]'):
        value = node['v-gallery-collection-item']
        full = re.search(r"sourceFull\s*:\s*['\"]([^'\"]+)", value)
        medium = re.search(r"source\s*:\s*['\"]([^'\"]+)", value)
        if not full and not medium:
            raise RuntimeError('Gallery item has no recognizable image source')
        target = urljoin(url,(full or medium)[1]); expected.append(target)
        if medium: mapping[urljoin(url,medium[1])] = target
        for child in node.select('[style]'):
            for thumb in re.findall(r'url\([\s\'"]*([^\)\'"\s]+)',child['style']):
                mapping[urljoin(url,thumb)] = target
    for img in article.select('img'):
        src = img.get('src') or img.get('data-src')
        if src and not src.startswith('data:'):
            expected.append(urljoin(url,src))
    header = article.select_one('vue-news-header')
    if header and header.get('thumbnail'):
        expected.append(urljoin(url,header['thumbnail']))
    title = header.get('title','') if header else ''
    return mapping, list(dict.fromkeys(expected)), title


def read_state(path: Path) -> dict:
    if not path.exists():
        return {'schema':1,'tracking_since':None,'articles':{}}
    state = json.loads(path.read_text())
    if state.get('schema') != 1 or not isinstance(state.get('articles'),dict):
        raise ValueError('Unsupported or damaged manifest; preserve it and inspect before rerunning')
    return state


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def already_saved(entry: dict | None, output: Path) -> bool:
    if not entry or entry.get('status') != 'complete':
        return False
    pdf = output/entry['pdf']
    return pdf.is_file() and entry.get('sha256') == file_hash(pdf)


def embed_images(soup: BeautifulSoup, expected: list[str], mapping: dict, cache: Path, url: str) -> dict:
    """Recover images hidden by v-if, then embed every image before printing."""
    present = {mapping.get(urljoin(url,i.get('src','')),urljoin(url,i.get('src',''))) for i in soup.select('img[src]')}
    missing = [src for src in expected if mapping.get(src,src) not in present]
    if missing:
        heading = soup.new_tag('h2'); heading.string='Дополнительные изображения';soup.append(heading)
        for src in missing:
            img=soup.new_tag('img',src=mapping.get(src,src));soup.append(img)
        LOG.info('Recovered %d source images not mounted in the visible page',len(missing))
    nodes = list(soup.select('img'))
    sources = []
    for node in nodes:
        src=node.get('src')
        if not src:raise RuntimeError('Image has no source')
        src=urljoin(url,src);src=mapping.get(src,src);node['src']=src;sources.append(src)
    unique = list(dict.fromkeys(sources))
    def download(src):
        if src.startswith('data:'):
            return src,None,None
        path=cache/hashlib.sha256(src.encode()).hexdigest()
        data=path.read_bytes() if path.exists() else fetch(src)
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load();size=im.size;kind=im.format
        except Exception:
            # Keep valid SVG artwork; Chromium validates decoding before PDF output.
            if b'<svg' not in data[:4096]:raise RuntimeError(f'Not a decodable image: {src}')
            size=(100,100);kind='SVG'
        if not path.exists():path.write_bytes(data)
        mime={'JPEG':'image/jpeg','PNG':'image/png','WEBP':'image/webp','GIF':'image/gif','SVG':'image/svg+xml','AVIF':'image/avif'}.get(kind,'application/octet-stream')
        return 'data:'+mime+';base64,'+base64.b64encode(data).decode(),size,hashlib.sha256(data).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads=dict(zip(unique,pool.map(download,unique)))
    for node in nodes:
        src=node['src'];uri,size,_=downloads[src];node['src']=uri
        inline=node.get('data-archive-inline')=='true'
        node.attrs={k:v for k,v in node.attrs.items() if k in ('src','alt')}
        if inline or (size and size[0]<=80 and size[1]<=80):
            node['class']='inline-icon'
        else:
            figure=soup.new_tag('figure');node.wrap(figure)
            if node.get('alt','').strip():
                caption=soup.new_tag('figcaption');caption.string=node['alt'];figure.append(caption)
    return {'occurrences':len(nodes),'unique':len(unique),'recovered':len(missing),
            'sources':[{'url':src,'sha256':downloads[src][2]} for src in unique]}


def archive(browser, item: dict, output: Path, cache: Path, timeout: int) -> dict:
    url=canonical(item['url']);slug=urlsplit(url).path.strip('/').split('/')[-1]
    source=fetch(url+'?pjax=1&consumer=pc-browser',ajax=True).decode('utf-8')
    originals,expected,title=source_inventory(source,url)
    title=title or item.get('title') or slug
    page=browser.new_page(viewport={'width':1440,'height':1000},locale='ru-RU')
    try:
        # Retain the article's explicit fallback ship/resource names rather than
        # depending on the separately loaded game-entity API.
        stable_source=re.sub(r'<vue-mk-entity\b[^>]*>(.*?)</vue-mk-entity>',r'<span>\1</span>',source,flags=re.S)
        page.route('**/*pjax=1*',lambda route: route.fulfill(status=200,content_type='text/html; charset=utf-8',body=stable_source) if urlsplit(route.request.url).path==urlsplit(url).path else route.continue_())
        page.goto(url,wait_until='domcontentloaded',timeout=timeout)
        page.wait_for_selector('.news-detail__content',timeout=timeout)
        page.wait_for_function("() => document.querySelector('.news-detail__content')?.textContent.length > 300",timeout=timeout)
        page.wait_for_function("() => !document.querySelector('vue-gallery-collection')",timeout=timeout)
        # Let the site's own widget initialization settle, then scroll to trigger lazy resources.
        page.wait_for_timeout(2500)
        page.evaluate("async () => { for(let y=0;y<document.body.scrollHeight;y+=900){window.scrollTo(0,y);await new Promise(r=>setTimeout(r,60));} window.scrollTo(0,0); }")
        published=item.get('publication_start_human','')
        data=page.evaluate((HERE/'extract.js').read_text(),{'originals':originals,'title':title,'url':url,'published':published})
    finally:
        page.close()
    soup=BeautifulSoup(data['html'],'html.parser')
    stats=embed_images(soup,expected,originals,cache,url)
    # The exported document is inert and standalone; all article images are embedded.
    for tag in soup.select('script,iframe,object,embed,link,style'):tag.decompose()
    css=(HERE/'print.css').read_text()
    document='<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body><article>'+str(soup)+'</article></body></html>'
    stem=slug+'-'+hashlib.sha256(url.encode()).hexdigest()[:8]
    html_path=output/(stem+'.html');pdf_path=output/(stem+'.pdf');temporary=output/(stem+'.partial.pdf')
    html_path.write_text(document,encoding='utf-8')
    page=browser.new_page(viewport={'width':1100,'height':900},java_script_enabled=True)
    try:
        page.goto(html_path.resolve().as_uri(),wait_until='load',timeout=timeout)
        check=page.evaluate('''async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode().catch(()=>{})));return {count:document.images.length,broken:[...document.images].filter(i=>!i.complete||!i.naturalWidth).length}}''')
        if check['broken'] or check['count']!=stats['occurrences']:
            raise RuntimeError(f'Image validation failed: {check}')
        page.pdf(path=str(temporary),print_background=True,prefer_css_page_size=True,display_header_footer=True,
                 header_template='<span></span>',footer_template='<div style="font-size:8px;width:100%;text-align:center;color:#64748b"><span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        reader=PdfReader(temporary)
        if not reader.pages or not any(p.extract_text().strip() for p in reader.pages):
            raise RuntimeError('PDF has no readable article text')
        page_count=len(reader.pages)
        temporary.replace(pdf_path)
    finally:
        page.close()
        temporary.unlink(missing_ok=True)
    result={'status':'complete','url':url,'title':title,'pdf':pdf_path.name,'html':html_path.name,
            'sha256':file_hash(pdf_path),'pages':page_count,'images':stats,
            'publication_start':item.get('publication_start'),'saved_at':datetime.now(timezone.utc).isoformat()}
    write_json(output/(stem+'.json'),result)
    LOG.info('Saved %s (%d pages, %d image occurrences)',pdf_path.name,page_count,stats['occurrences'])
    return result


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE.parents[1]/'output'/'lesta-news',help='PDFs, offline HTML, and manifest directory')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--backfill',type=int,metavar='N',help='Save the latest N official updates, including past releases')
    group.add_argument('--url',action='append',help='Save a specific news URL (repeatable; explicit URLs can include public tests)')
    group.add_argument('--list',type=int,metavar='N',help='List the latest N official updates without exporting')
    parser.add_argument('--force',action='store_true',help='Re-export already saved selected articles')
    parser.add_argument('--max-pages',type=int,default=50,help='Maximum news list pages to inspect; fail if insufficient')
    parser.add_argument('--timeout',type=int,default=90000,help='Browser operation timeout in milliseconds')
    parser.add_argument('--browser',choices=['auto','chrome','chromium'],default='auto')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.max_pages<1 or args.timeout<1000 or any(n is not None and n<1 for n in [args.backfill,args.list]):
        parser.error('Counts must be positive; timeout must be at least 1000ms')
    if not shutil.which('curl'):parser.error('curl is required')
    if args.list:
        for row in discover(args.list,None,args.max_pages):print(f"{row['publication_start_human']}  {row['title']}\n{row['url']}")
        return 0
    output=args.output.expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    # Advisory process lock is automatically released even if this process crashes.
    import fcntl
    with (output/'.archive.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another archive process is using this output directory')
        state_path=output/'manifest.json';state=read_state(state_path)
        if args.url:
            items=[{'url':canonical(u)} for u in dict.fromkeys(args.url)]
        elif args.backfill:
            items=discover(args.backfill,None,args.max_pages)
        else:
            start=state['tracking_since'];items=discover(1 if start is None else None,start,args.max_pages)
            if start is None and items:
                # Persist the first-run boundary even on failure; that article remains retryable.
                state['tracking_since']=items[0]['publication_start'];write_json(state_path,state)
        if not items:raise RuntimeError('No matching official articles found')
        if not args.url and not args.backfill:
            known={i['url'] for i in items}
            items += [{'url':u} for u,e in state['articles'].items() if e.get('status')=='failed' and u not in known and '/news/game-updates/' in u]
        pending=[i for i in items if args.force or not already_saved(state['articles'].get(i['url']),output)]
        LOG.info('Selected %d articles; %d need export',len(items),len(pending))
        if not pending:return 0
        cache=output/'.image-cache';cache.mkdir(exist_ok=True)
        failures=0
        with sync_playwright() as pw:
            launch={'headless':True,'timeout':args.timeout}
            if args.browser=='chrome' or (args.browser=='auto' and (sys.platform=='darwin' and Path('/Applications/Google Chrome.app').exists())):
                launch['channel']='chrome'
            browser=pw.chromium.launch(**launch)
            try:
                for item in pending:
                    try:
                        state['articles'][item['url']]=archive(browser,item,output,cache,args.timeout)
                    except Exception as exc:
                        failures+=1;LOG.error('%s: %s',item['url'],exc)
                        previous=state['articles'].get(item['url'],{})
                        # Preserve an earlier valid PDF when a forced refresh fails.
                        if not already_saved(previous,output):
                            state['articles'][item['url']]={'status':'failed','url':item['url'],'error':str(exc)}
                    write_json(state_path,state)
            finally:browser.close()
        return 1 if failures else 0


if __name__=='__main__':
    try:sys.exit(main())
    except (RuntimeError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
        LOG.error('%s',exc);sys.exit(1)
