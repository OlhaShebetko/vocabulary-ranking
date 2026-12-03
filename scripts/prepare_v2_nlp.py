"""Download/check the pinned WordNet corpus; never access any image dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import ssl
import sys
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.v2.method import V2Config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',default='.cache/v2-nlp');parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();config=V2Config();root=Path(args.directory);archive=root/'corpora/wordnet.zip'
    url=f'https://raw.githubusercontent.com/nltk/nltk_data/{config.wordnet_revision}/packages/corpora/wordnet.zip'
    if archive.exists():data=archive.read_bytes()
    else:
        if args.verify:raise FileNotFoundError('Pinned WordNet archive not downloaded')
        import certifi
        with urllib.request.urlopen(url,context=ssl.create_default_context(cafile=certifi.where()),timeout=60) as response:data=response.read()
    if hashlib.sha256(data).hexdigest()!=config.wordnet_sha256:raise ValueError('Pinned WordNet SHA-256 mismatch; nothing written')
    root.mkdir(parents=True,exist_ok=True);archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        temporary=archive.with_suffix('.partial');temporary.write_bytes(data);os.replace(temporary,archive)
    metadata={'repository':'nltk/nltk_data','revision':config.wordnet_revision,'url':url,'sha256':config.wordnet_sha256}
    source=root/'wordnet-source.json'
    if source.exists() and json.loads(source.read_text())!=metadata:raise ValueError('Existing WordNet source metadata differs')
    if not source.exists():source.write_text(json.dumps(metadata,indent=2)+'\n')
    print('Verified pinned WordNet 3.0:',archive)


if __name__=='__main__':main()
