"""Offline regression checks; no website or browser required."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

spec=importlib.util.spec_from_file_location('archive',Path(__file__).with_name('archive.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class ArchiveTests(unittest.TestCase):
    def test_article_canonicalization_and_scope(self):
        self.assertEqual(a.canonical('/news/game-updates/update-26-10/?pjax=1#x'),a.BASE+'/ru/news/game-updates/update-26-10/')
        for url in ['https://example.com/ru/news/game-updates/a/','https://korabli.su/ru/news/','http://korabli.su/ru/news/game-updates/a/']:
            with self.assertRaises(ValueError):a.canonical(url)

    def test_original_gallery_image_survives_thumbnail(self):
        source='''<div class="news-detail__content"><vue-news-header title="Version" thumbnail="/cover.png"></vue-news-header><div v-gallery-collection-item="push({source: '/medium.jpg', sourceFull: '/full.jpg'})"><div style="background-image:url('/small.jpg')"></div></div><img data-src="/lazy.png"></div>'''
        mapping,expected,title=a.source_inventory(source,a.BASE+'/ru/news/game-updates/v/')
        self.assertEqual(mapping[a.BASE+'/small.jpg'],a.BASE+'/full.jpg')
        self.assertEqual(mapping[a.BASE+'/medium.jpg'],a.BASE+'/full.jpg')
        self.assertEqual(set(expected),{a.BASE+'/full.jpg',a.BASE+'/lazy.png',a.BASE+'/cover.png'})
        self.assertEqual(title,'Version')

    def test_discovery_paginates_and_does_not_stop_at_known_first_item(self):
        def row(slug,stamp):return {'link':f'/ru/news/game-updates/{slug}/','publication_start':stamp}
        responses=[{'news':[row('newest',40),row('missed',30)],'has_next':True},{'news':[row('boundary',20),row('old',10)],'has_next':True}]
        with patch.object(a,'fetch',side_effect=[json.dumps(r).encode() for r in responses]),patch.object(a.time,'sleep'):
            result=a.discover(None,20,3)
        self.assertEqual([r['publication_start'] for r in result],[40,30,20])

    def test_incomplete_scan_does_not_silently_pass(self):
        with patch.object(a,'fetch',return_value=b'{"news": [], "has_next": true}'):
            with self.assertRaises(RuntimeError):a.discover(2,None,1)

    def test_corrupt_or_deleted_pdf_is_retried(self):
        with TemporaryDirectory() as d:
            root=Path(d);p=root/'x.pdf';p.write_bytes(b'original')
            entry={'status':'complete','pdf':'x.pdf','sha256':a.file_hash(p)}
            self.assertTrue(a.already_saved(entry,root))
            p.write_bytes(b'changed');self.assertFalse(a.already_saved(entry,root))
            p.unlink();self.assertFalse(a.already_saved(entry,root))
            self.assertFalse(a.already_saved({'status':'failed'},root))

    def test_missing_image_failure_propagates(self):
        with TemporaryDirectory() as d,patch.object(a,'fetch',side_effect=RuntimeError('missing')):
            soup=a.BeautifulSoup('<p>text</p>','html.parser')
            with self.assertRaises(RuntimeError):
                a.embed_images(soup,[a.BASE+'/missing.jpg'],{},Path(d),a.BASE)
            self.assertEqual(len(soup.select('img')),1)

if __name__=='__main__':unittest.main()
