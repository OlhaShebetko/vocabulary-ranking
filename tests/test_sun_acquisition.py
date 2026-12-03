"""No real SUN397 archive/network needed; original selection parity is explicit."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest
from vocabulary_ranking.datasets import DatasetPartition, DataLeakageError, DatasetValidationError
from vocabulary_ranking.datasets.schema import require_development
from vocabulary_ranking.datasets.builders import sun_subset
from vocabulary_ranking.datasets import sun_acquisition as acquisition
from vocabulary_ranking.__main__ import main


@pytest.fixture
def archive(tmp_path):
    full = tmp_path/'full';full.mkdir()
    names = [f'/a/scene_{i:03}' for i in range(5)]
    (full/'ClassName.txt').write_text('\n'.join(names)+'\n')
    for i,name in enumerate(names):
        directory = full/name.lstrip('/');directory.mkdir(parents=True)
        for j in range(6):
            Image.new('RGB',(4,3),(i*30+j,10,20)).save(directory/f'{j}.png')
    compressed = tmp_path/'fixture.tar.gz'
    with tarfile.open(compressed,'w:gz') as tar:
        # Class metadata may occur after images in the real archive.
        for image in sorted(full.rglob('*.png')):
            tar.add(image,arcname='SUN397/'+image.relative_to(full).as_posix())
        tar.add(full/'ClassName.txt',arcname='SUN397/ClassName.txt')
    return compressed,full


def extract(archive,output,**kwargs):
    compressed,_ = archive
    return acquisition.extract_subset(compressed,output,categories=3,per_category=2,
        expected_sha256=acquisition.file_hash(compressed),**kwargs)


def test_selection_matches_original_full_tree_and_is_deterministic(archive,tmp_path):
    compressed,full = archive
    names = (full/'ClassName.txt').read_text().splitlines()
    rng = random.Random(42)
    chosen = sorted(rng.sample(sorted(names),3))
    expected = []
    for name in chosen:
        expected.extend(p.relative_to(full).as_posix() for p in sorted(rng.sample(sorted((full/name.lstrip('/')).rglob('*.png')),2)))
    first = extract(archive,tmp_path/'subset')
    second = extract(archive,tmp_path/'repeat')
    assert first['images'] == second['images']
    assert first['selected_categories'] == chosen
    assert {r['relative_path'] for r in first['images']} == set(expected)
    assert (tmp_path/'subset/ClassName.txt').read_text() == (full/'ClassName.txt').read_text()
    compact = sun_subset(tmp_path/'subset',categories=3,per_category=2)
    complete = sun_subset(full,categories=3,per_category=2)
    assert [(s.group_id,s.image_sha256,s.scene) for s in compact.samples] == [(s.group_id,s.image_sha256,s.scene) for s in complete.samples]
    assert len(compact.samples)==6
    assert compact.metadata.dataset_role.value=='external_test'
    assert all(s.reference_annotations['acquisition']['archive_sha256']==first['archive']['sha256'] for s in compact.samples)
    with pytest.raises(DataLeakageError):
        require_development(DatasetPartition(compact,'cross_domain_test',compact.samples))
    with pytest.raises(DatasetValidationError,match='settings mismatch'):
        sun_subset(tmp_path/'subset',categories=3,per_category=2,seed=43)


def test_image_hash_corruption_and_population_changes_fail(archive,tmp_path):
    output=tmp_path/'subset';m=extract(archive,output)
    p=output/m['images'][0]['relative_path'];original=p.read_bytes()
    Image.new('RGB',(4,3),'blue').save(p)
    with pytest.raises(DataLeakageError,match='hash changed'):
        sun_subset(output,categories=3,per_category=2)
    p.write_bytes(original)
    Image.new('RGB',(4,3),'blue').save(p.with_name('extra.png'))
    with pytest.raises(DatasetValidationError,match='population changed'):
        sun_subset(output,categories=3,per_category=2)


def test_overlap_aborts_before_publication(archive,tmp_path):
    source=extract(archive,tmp_path/'known')
    coco=tmp_path/'coco';coco.mkdir()
    (coco/'coco.png').write_bytes((tmp_path/'known'/source['images'][0]['relative_path']).read_bytes())
    output=tmp_path/'blocked'
    with pytest.raises(DataLeakageError,match='overlap'):
        extract(archive,output,coco_val2017=coco)
    assert not output.exists()
    assert not list(tmp_path.glob('.sun397-stage-*'))


def test_bad_checksum_and_missing_classes(tmp_path,archive):
    with pytest.raises(DatasetValidationError,match='SHA-256 mismatch'):
        acquisition.extract_subset(archive[0],tmp_path/'bad',expected_sha256='0'*64)
    missing=tmp_path/'missing.tar.gz'
    with tarfile.open(missing,'w:gz'):pass
    with pytest.raises(DatasetValidationError,match='ClassName'):
        acquisition.extract_subset(missing,tmp_path/'out',expected_sha256=acquisition.file_hash(missing))


def test_unsafe_archive_member_rejected(tmp_path):
    path=tmp_path/'unsafe.tar.gz'
    with tarfile.open(path,'w:gz') as tar:
        item=tarfile.TarInfo('../../escape');item.size=1;tar.addfile(item,BytesIO(b'x'))
    with pytest.raises(DatasetValidationError,match='Unsafe'):
        acquisition.extract_subset(path,tmp_path/'output',expected_sha256=acquisition.file_hash(path))
    assert not (tmp_path/'output').exists()


def test_download_is_pinned_cached_cleanup_and_reuse(archive,tmp_path,monkeypatch):
    compressed,_=archive
    monkeypatch.setattr(acquisition,'ARCHIVE_SHA256',acquisition.file_hash(compressed))
    monkeypatch.setattr(acquisition,'ARCHIVE_SIZE',compressed.stat().st_size)
    def download(repo,**kwargs):
        assert repo==acquisition.REPOSITORY
        assert kwargs['revision']==acquisition.REVISION
        assert kwargs['repo_type']=='model'
        target=Path(kwargs['local_dir'])/kwargs['filename'];target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(compressed.read_bytes());return str(target)
    mocked=Mock(side_effect=download)
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(hf_hub_download=mocked))
    output=tmp_path/'subset'
    first=acquisition.download_sun397(output,cache_dir=tmp_path/'cache',categories=3,per_category=2,delete_archive=True)
    assert not first['archive_cached']
    assert first['dataset_a_overlap_check']['status']=='not_checked'
    repeated=acquisition.download_sun397(output,cache_dir=tmp_path/'cache',categories=3,per_category=2,local_files_only=True)
    assert repeated['images']==first['images']
    mocked.assert_called_once()


def test_failed_preparation_keeps_archive(archive,tmp_path,monkeypatch):
    compressed,_=archive
    monkeypatch.setattr(acquisition,'ARCHIVE_SHA256','0'*64)
    monkeypatch.setattr(acquisition,'ARCHIVE_SIZE',compressed.stat().st_size)
    target=tmp_path/'cache/sun397'/acquisition.REVISION/acquisition.ARCHIVE
    target.parent.mkdir(parents=True);target.write_bytes(compressed.read_bytes())
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(hf_hub_download=Mock(return_value=str(target))))
    with pytest.raises(DatasetValidationError,match='SHA-256'):
        acquisition.download_sun397(tmp_path/'out',cache_dir=tmp_path/'cache',categories=3,per_category=2,delete_archive=True)
    assert target.is_file()
    assert not (tmp_path/'out').exists()


def test_cli_dispatch(monkeypatch,tmp_path,capsys):
    from vocabulary_ranking.datasets import sun_command
    operation=Mock(return_value={'output_dir':str(tmp_path),'dataset_role':'external_test',
        'selection':{'seed':42,'categories':100,'per_category':20},'unique_images':2000,
        'archive_cached':False,'dataset_a_overlap_check':{'status':'not_checked'}})
    monkeypatch.setattr(sun_command,'download_sun397',operation)
    assert main(['download-sun397','--output-dir',str(tmp_path),'--delete-archive'])==0
    assert operation.call_args.kwargs['categories']==100 and operation.call_args.kwargs['per_category']==20


def test_default_100_by_20_fixture_counts(tmp_path):
    path=tmp_path/'population.tar.gz'
    names=[f'/a/scene_{i:03}' for i in range(105)]
    with tarfile.open(path,'w:gz') as tar:
        payload=('\n'.join(names)+'\n').encode();info=tarfile.TarInfo('SUN397/ClassName.txt');info.size=len(payload);tar.addfile(info,BytesIO(payload))
        for i,name in enumerate(names):
            for j in range(21):
                index=i*21+j
                stream=BytesIO();Image.new('RGB',(2,2),(index%256,index//256,10)).save(stream,format='PNG');payload=stream.getvalue()
                info=tarfile.TarInfo('SUN397'+name+f'/{j:03}.png');info.size=len(payload);tar.addfile(info,BytesIO(payload))
    result=acquisition.extract_subset(path,tmp_path/'subset',expected_sha256=acquisition.file_hash(path))
    counts=Counter(r['scene_category'] for r in result['images'])
    assert len(counts)==100 and set(counts.values())=={20}
    assert result['unique_images']==2000 and len({r['sha256'] for r in result['images']})==2000


@pytest.mark.parametrize('categories,per_category,error',[(6,2,'exceeds'),(3,7,'needs')])
def test_insufficient_population_fails_no_category_substitution(archive,tmp_path,categories,per_category,error):
    with pytest.raises(DatasetValidationError,match=error):
        acquisition.extract_subset(archive[0],tmp_path/'out',categories=categories,per_category=per_category,
            expected_sha256=acquisition.file_hash(archive[0]))
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('damage,error',[('duplicate','Duplicate'),('corrupt','Corrupt')])
def test_invalid_selected_images_fail_atomically(archive,tmp_path,damage,error):
    compressed,full=archive
    images=sorted(full.rglob('*.png'))
    images[1].write_bytes(images[0].read_bytes() if damage=='duplicate' else b'corrupt')
    with tarfile.open(compressed,'w:gz') as tar:
        tar.add(full,arcname='SUN397')
    with pytest.raises(DatasetValidationError,match=error):
        acquisition.extract_subset(compressed,tmp_path/'out',categories=5,per_category=6,
            expected_sha256=acquisition.file_hash(compressed))
    assert not (tmp_path/'out').exists()


def test_failed_offline_download_is_actionable(tmp_path,monkeypatch):
    mocked=Mock(side_effect=OSError('not cached'))
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(hf_hub_download=mocked))
    with pytest.raises(acquisition.SUNDownloadError,match='No alternate dataset'):
        acquisition.download_sun397(tmp_path/'out',cache_dir=tmp_path/'cache',local_files_only=True)
    assert mocked.call_args.kwargs['local_files_only'] is True
    assert not (tmp_path/'out').exists()
