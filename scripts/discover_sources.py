"""Discover public dataset links using Scrapling's parser, without assigning labels.

The fitted models use the cited material/fibre manifests, never search results.
No authentication, HAR capture, CAPTCHA bypass, or private endpoints are needed.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import urllib.robotparser

DEFAULT_URLS=['https://huggingface.co/datasets/Jhamz/BiodegradableFabricsDataset',
              'https://zenodo.org/records/3384962',
              'https://data.mendeley.com/datasets/sckhb4fk2s/1']


def discover(url):
    from scrapling.parser import Selector
    parsed=urllib.parse.urlsplit(url)
    if parsed.scheme!='https':raise ValueError('HTTPS required')
    robots=urllib.robotparser.RobotFileParser(urllib.parse.urlunsplit((parsed.scheme,parsed.netloc,'/robots.txt','','')))
    try:
        robots.read()
        if not robots.can_fetch('FiberQualityLab',url):return dict(url=url,status='robots_disallowed',links=[])
    except OSError:return dict(url=url,status='robots_unavailable_manual_review',links=[])
    req=urllib.request.Request(url,headers={'User-Agent':'FiberQualityLab/1.0 academic dataset discovery'})
    with urllib.request.urlopen(req,timeout=30) as r:html=r.read(5*1024*1024).decode('utf-8',errors='replace')
    page=Selector(html)
    links=[]
    for node in page.css('a'):
        href=node.attrib.get('href','');text=node.get_all_text().strip()
        absolute=urllib.parse.urljoin(url,href)
        if any(term in (href+' '+text).lower() for term in ['dataset','download','license','licence','doi.org','github','data.mendeley','figshare','zenodo']):
            links.append(dict(text=text[:200],url=absolute))
    return dict(url=url,status='retrieved',links=links,license_verified=False,
                note='Discovery only. Inspect source, license, labels, specimen identity and file checksums before training.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--url',action='append');p.add_argument('--output',default='reports/discovered_sources.json');a=p.parse_args();results=[]
    for u in a.url or DEFAULT_URLS:
        try:results.append(discover(u))
        except Exception as e:results.append(dict(url=u,status='error',error=str(e)))
        time.sleep(1)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(results,indent=2));print(out)

if __name__=='__main__':main()
