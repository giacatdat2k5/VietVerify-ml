import argparse
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')


def main():
    parser = argparse.ArgumentParser(description='Đồng bộ dataset trực tiếp từ VietVerify backend')
    parser.add_argument('--url', default=os.getenv('VIETVERIFY_BACKEND_URL', 'http://localhost:3456'))
    parser.add_argument('--key', default=os.getenv('ML_DATASET_API_KEY'))
    parser.add_argument('--output', default='data/dataset.csv')
    args = parser.parse_args()
    if not args.key:
        raise SystemExit('Thiếu ML_DATASET_API_KEY.')
    request = urllib.request.Request(args.url.rstrip('/') + '/api/admin/dataset/ml-export', headers={'x-ml-dataset-key': args.key})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    rows = payload.get('rows', [])
    if not rows:
        raise SystemExit('Backend chưa có bản ghi đã gắn nhãn để đồng bộ.')
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, encoding='utf-8-sig')
    print(f'Đã đồng bộ {len(rows)} bản ghi vào {output}')


if __name__ == '__main__':
    main()
