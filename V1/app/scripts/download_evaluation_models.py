"""Explicit, opt-in online preparation. Normal evaluation never calls this script."""
import argparse
import os
from pathlib import Path
import sys
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation_metrics import IQA_FILES, IQA_URLS, IQA_SHA256, digest


def main():
    p = argparse.ArgumentParser(description='Download optional quality weights into resources/models/quality')
    p.add_argument('--resources', default=str(Path(__file__).resolve().parents[2] / 'resources'))
    p.add_argument('--models', nargs='+', choices=list(IQA_FILES), default=list(IQA_FILES))
    a = p.parse_args()
    folder = Path(a.resources).resolve() / 'models/quality'
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        destination = folder / IQA_FILES[name]
        if destination.is_file():
            if digest(destination) == IQA_SHA256[name]:
                print(name + ': existing verified file'); continue
            raise ValueError('已有文件校验不符，未覆盖：' + str(destination))
        temp = destination.with_suffix(destination.suffix + '.part')
        try:
            print('Downloading ' + name + ' -> ' + str(destination), flush=True)
            with urllib.request.urlopen(IQA_URLS[name], timeout=60) as r, temp.open('wb') as f:
                while True:
                    chunk = r.read(1024*1024)
                    if not chunk: break
                    f.write(chunk)
            if digest(temp) != IQA_SHA256[name]:
                raise ValueError('下载校验失败：' + name)
            os.replace(temp, destination)
        finally:
            if temp.exists(): temp.unlink()
    print('完成。离线电脑需复制这些权重及对应运行环境。')


if __name__ == '__main__': main()
