"""Prepare generated Colab-local WAV copies; Drive archives remain read-only."""
import json
from pathlib import Path
import shutil
import zipfile
import zlib

YEARS=['4차년도','5차년도','5차년도_2차']


def prepare_audio(drive_data, output):
    drive_data,output=Path(drive_data),Path(output)
    for year in YEARS:
        if not (drive_data/(year+'.zip')).is_file():
            raise FileNotFoundError(drive_data/(year+'.zip'))
    for year in YEARS:
        archive_path=drive_data/(year+'.zip')
        destination=output/year
        destination.mkdir(parents=True,exist_ok=True)
        stat=archive_path.stat()
        signature=dict(path=str(archive_path),size=stat.st_size,mtime_ns=stat.st_mtime_ns)
        marker=destination/'.archive_identity.json'
        if marker.exists():
            if json.loads(marker.read_text())!=signature:
                raise ValueError('Archive identity changed: choose a new local extraction root')
        elif any(destination.iterdir()):
            raise ValueError('Nonempty extraction directory without identity: choose a new root')
        marker.write_text(json.dumps(signature),encoding='utf-8')
        complete=destination/'.extraction_complete.json'
        if complete.exists() and json.loads(complete.read_text())==signature:
            print('Reusing extracted WAVs: '+year,flush=True)
            continue
        with zipfile.ZipFile(archive_path) as archive:
            members=[item for item in archive.infolist() if not item.is_dir()
                     and item.filename.lower().endswith('.wav') and '__MACOSX' not in Path(item.filename).parts]
            if not members: raise ValueError('Archive contains no WAVs')
            targets=set()
            for item in members:
                target=(destination/item.filename).resolve()
                if not target.is_relative_to(destination.resolve()) or target in targets:
                    raise ValueError('Unsafe or duplicate ZIP member')
                targets.add(target)
            needed=sum(item.file_size for item in members
                       if not (destination/item.filename).exists())
            if needed>shutil.disk_usage(destination).free:
                raise RuntimeError('Insufficient Colab disk; free space or use a larger runtime')
            print(f'Extracting/rechecking {year}: {len(members):,} WAV members',flush=True)
            for item in members:
                target=destination/item.filename
                if target.exists() and target.stat().st_size==item.file_size:
                    crc=0
                    with target.open('rb') as stream:
                        for block in iter(lambda:stream.read(1024*1024),b''): crc=zlib.crc32(block,crc)
                    if crc==item.CRC: continue
                target.parent.mkdir(parents=True,exist_ok=True)
                partial=target.with_name(target.name+'.embedding-extract-part')
                with archive.open(item) as source,partial.open('wb') as sink:
                    shutil.copyfileobj(source,sink)
                partial.replace(target)
        complete.write_text(json.dumps(signature),encoding='utf-8')
    return output
