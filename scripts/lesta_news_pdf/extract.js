({originals, title, url, published}) => {
  const root = document.querySelector('.news-detail__content');
  if (!root) throw new Error('Article structure not found');
  const copy = root.cloneNode(true);
  const oldNodes = [root, ...root.querySelectorAll('*')];
  const newNodes = [copy, ...copy.querySelectorAll('*')];
  const backgroundSources = [];
  const urlPattern = /url\(["']?(.*?)["']?\)/g;
  // Save computed image backgrounds before dropping the screen-only stylesheet.
  oldNodes.forEach((old, index) => {
    const node = newNodes[index];
    const backgrounds = [];
    for (const pseudo of [null, '::before', '::after']) {
      // Calendar pseudo-elements are repeated decorative bar textures, not article images.
      if (pseudo && old.matches('.mk-calendar__event')) continue;
      const css = getComputedStyle(old, pseudo);
      if (pseudo && ['none', 'normal'].includes(css.content)) continue;
      for (const match of css.backgroundImage.matchAll(urlPattern)) {
        const src = match[1];
        if (src && /^https?:\/\//.test(src) && !old.closest('svg')) backgrounds.push(src);
      }
    }
    for (const src of [...new Set(backgrounds)]) {
      const image = document.createElement('img');
      image.src = originals[src] || src;
      image.alt = '';
      if (old.matches('span,i,a.btn,[class*=icon]')) image.dataset.archiveInline = 'true';
      image.dataset.archiveBackground = 'true';
      node.prepend(image);
      backgroundSources.push(image.src);
    }
    if (old.tagName === 'IMG') {
      const src = old.currentSrc || old.getAttribute('src') || old.dataset.src;
      if (src) node.src = originals[src] || new URL(src, location.href).href;
      if ((old.width <= 80 && old.height <= 80) || old.closest('span[class*=icon]')) node.dataset.archiveInline = 'true';
      node.removeAttribute('srcset');
      node.removeAttribute('sizes');
      node.removeAttribute('loading');
    }
  });
  copy.querySelectorAll('iframe').forEach(e => { const a=document.createElement('a'); a.href=e.src || url; a.textContent='Видео / встроенное содержимое (открыть на сайте)'; const p=document.createElement('p');p.className='video-link';p.append(a);e.replaceWith(p); });
  copy.querySelectorAll('script,style,link,iframe,button,input,select,svg,.loader,.back-panel,.ps__rail-x,.ps__rail-y,.news-advice-to-read,.mk-sections-menu,.tabs-header,.tabs-nav').forEach(e => e.remove());
  // Keep labels for every tab beside their content; only remove duplicated tab navigation.
  copy.querySelectorAll('.tabs > .tabs-list,.tabs > .tabs-controls').forEach(e => e.remove());
  copy.querySelectorAll('video').forEach(e => {
    const div = document.createElement('div'); div.className = 'video-link';
    const videoURL = e.currentSrc || e.src || e.querySelector('source')?.src;
    const a = document.createElement('a'); a.href = videoURL || url; a.textContent = 'Видео (открыть на сайте)';
    if (e.poster) { const img = document.createElement('img'); img.src=e.poster; div.append(img); }
    div.append(a); e.replaceWith(div);
  });
  for (const e of [copy,...copy.querySelectorAll('*')]) {
    e.removeAttribute('style'); e.removeAttribute('hidden');
    e.removeAttribute('height'); e.removeAttribute('width');
    for (const attr of [...e.attributes]) {
      if (attr.name.startsWith('on') || attr.name.startsWith('v-') || attr.name.startsWith(':') || attr.name.startsWith('@')) e.removeAttribute(attr.name);
    }
    if (e.tagName === 'DETAILS') e.open = true;
    if (e.tagName === 'A' && e.getAttribute('href')) {
      const href = e.getAttribute('href');
      if (!href.startsWith('#')) e.href = new URL(href, location.href).href;
    }
  }
  // Discard decorative control glyphs, never article text.
  copy.querySelectorAll('i[class*="fa"],.fa-angles-down-wrapper').forEach(e=>e.remove());
  if (copy.querySelector('.custom-section h1')) copy.querySelector('.news-header')?.remove();
  if (!copy.querySelector('h1')) { const h=document.createElement('h1');h.textContent=title;copy.prepend(h); }
  const source=document.createElement('p');source.className='source';
  const link=document.createElement('a');link.href=url;link.textContent=url;
  source.append(`${published || ''} · `,link);copy.querySelector('h1').after(source);
  return {html:copy.innerHTML, backgroundSources, text:copy.textContent, imageCount:copy.querySelectorAll('img').length};
}
