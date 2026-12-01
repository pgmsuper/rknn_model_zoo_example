import argparse
import csv
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen


DEFAULT_CSV = 'coco-val2017-mini500.csv'
DEFAULT_OUTPUT_DIR = 'coco-val2017-mini500'
DEFAULT_DATASET_LIST = 'calibration_dataset.txt'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Download coco-val2017-mini500 images and create an RKNN calibration list.')
    parser.add_argument('--csv', default=DEFAULT_CSV,
                        help='source CSV containing image URLs (default: {})'.format(DEFAULT_CSV))
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR,
                        help='image destination directory (default: {})'.format(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--dataset-list', default=DEFAULT_DATASET_LIST,
                        help='calibration list filename created inside --output-dir '
                             '(default: {})'.format(DEFAULT_DATASET_LIST))
    parser.add_argument('--workers', type=int, default=8,
                        help='parallel downloads (default: 8)')
    parser.add_argument('--retries', type=int, default=3,
                        help='retries for each failed URL (default: 3)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.retries < 1:
        parser.error('--retries must be positive')
    return args


def read_urls(csv_path):
    urls = []
    with open(csv_path, 'r', newline='') as csv_file:
        for row in csv.reader(csv_file):
            if not row:
                continue
            value = row[0].strip()
            if value.startswith('http://') or value.startswith('https://'):
                urls.append(value)
    if not urls:
        raise ValueError('No HTTP image URLs found in {}.'.format(csv_path))
    return urls


def make_filename(index, url):
    path = urlparse(url).path
    basename = unquote(os.path.basename(path))
    if not basename:
        basename = 'image_{:04d}.jpg'.format(index)
    return '{:04d}_{}'.format(index, basename)


def download_one(index, url, output_dir, retries):
    filename = make_filename(index, url)
    output_path = os.path.join(output_dir, filename)
    if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
        return index, filename, None, True

    temp_path = '{}.part'.format(output_path)
    error = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urlopen(request, timeout=30) as response:
                with open(temp_path, 'wb') as output_file:
                    while True:
                        data = response.read(1024 * 1024)
                        if not data:
                            break
                        output_file.write(data)
            if os.path.getsize(temp_path) == 0:
                raise ValueError('empty response')
            os.replace(temp_path, output_path)
            return index, filename, None, False
        except Exception as exception:
            error = exception
            if os.path.exists(temp_path):
                os.remove(temp_path)
            if attempt + 1 < retries:
                time.sleep(attempt + 1)

    return index, filename, '{}: {}'.format(type(error).__name__, error), False


def write_calibration_list(output_dir, filenames, list_name):
    list_path = os.path.join(output_dir, list_name)
    path_prefix = os.path.basename(os.path.normpath(output_dir)).replace('\\', '/')
    with open(list_path, 'w', newline='\n') as dataset_file:
        for filename in filenames:
            dataset_file.write('{}/{}\n'.format(path_prefix, filename))
    return list_path


def main():
    args = parse_args()
    csv_path = os.path.abspath(args.csv)
    output_dir = os.path.abspath(args.output_dir)
    if not os.path.isfile(csv_path):
        raise FileNotFoundError('CSV file not found: {}'.format(csv_path))

    urls = read_urls(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    shutil.copyfile(csv_path, os.path.join(output_dir, os.path.basename(csv_path)))

    print('Downloading {} images to {}'.format(len(urls), output_dir))
    results = {}
    failed = []
    downloaded = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(download_one, index, url, output_dir, args.retries)
            for index, url in enumerate(urls, start=1)
        ]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            index, filename, error, was_skipped = future.result()
            if error is None:
                results[index] = filename
                if was_skipped:
                    skipped += 1
                else:
                    downloaded += 1
            else:
                failed.append((index, urls[index - 1], error))
            if completed_count % 25 == 0 or completed_count == len(urls):
                print('Completed {}/{} (downloaded={}, skipped={}, failed={})'.format(
                    completed_count, len(urls), downloaded, skipped, len(failed)))

    filenames = [results[index] for index in sorted(results)]
    list_path = write_calibration_list(output_dir, filenames, args.dataset_list)
    print('Calibration list: {}'.format(list_path))
    print('Usable calibration images: {}'.format(len(filenames)))

    if failed:
        failed_path = os.path.join(output_dir, 'failed_urls.txt')
        with open(failed_path, 'w', newline='\n') as failed_file:
            for index, url, error in failed:
                failed_file.write('{}\t{}\t{}\n'.format(index, url, error))
        print('Failed URLs: {}'.format(failed_path))
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
