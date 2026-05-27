import argparse
import csv
import json
import math
import statistics
from pathlib import Path


OUTPUT_FIELDS = [
    'scene',
    'method',
    'seed',
    'render_mode',
    'PSNR',
    'SSIM',
    'LPIPS',
    'train_time',
    'step_time',
    'render_time',
    'gpu_memory',
    'active_sample_ratio',
    'skipped_sample_ratio',
    'status',
    'source_path',
]

ALIASES = {
    'PSNR': ('PSNR', 'psnr', 'test/psnr'),
    'SSIM': ('SSIM', 'ssim', 'test/ssim'),
    'LPIPS': ('LPIPS', 'lpips', 'lpips_vgg', 'test/lpips_vgg'),
    'train_time': ('train_time', 'train_time_seconds', 'total_train_time_sec'),
    'step_time': ('step_time', 'step_time_ms_mean', 'mean_step_time_ms'),
    'gpu_memory': ('gpu_memory', 'max_cuda_memory_mb', 'gpu_memory_mb'),
}

NUMERIC_FIELDS = [
    'PSNR',
    'SSIM',
    'LPIPS',
    'train_time',
    'step_time',
    'render_time',
    'gpu_memory',
    'active_sample_ratio',
    'skipped_sample_ratio',
]


def _read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _read_json(path):
    with open(path, 'r') as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        rows = payload.get('results')
        if isinstance(rows, list):
            return rows
        return [payload]
    raise ValueError(f'Unsupported JSON payload in {path}')


def _get(row, field):
    for key in ALIASES.get(field, (field,)):
        if key in row:
            return row[key]
    return row.get(field, '')


def _normalize_row(row, source_path, status='ok'):
    normalized = {field: '' for field in OUTPUT_FIELDS}
    for field in OUTPUT_FIELDS:
        if field in ('status', 'source_path'):
            continue
        normalized[field] = _get(row, field)
    normalized['status'] = row.get('status', status)
    normalized['source_path'] = str(source_path)
    return normalized


def read_result_file(path, strict=False):
    path = Path(path)
    if not path.exists():
        if strict:
            raise FileNotFoundError(f'Missing result file: {path}')
        row = {field: '' for field in OUTPUT_FIELDS}
        row['status'] = 'missing'
        row['source_path'] = str(path)
        return [row]

    if path.suffix.lower() == '.csv':
        rows = _read_csv(path)
    elif path.suffix.lower() == '.json':
        rows = _read_json(path)
    else:
        raise ValueError(f'Unsupported result file extension: {path}')
    return [_normalize_row(row, path) for row in rows]


def _numeric(value):
    if value in ('', None):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, '') for field in fields})


def build_summary(rows):
    groups = {}
    for row in rows:
        if row.get('status') == 'missing':
            continue
        key = (row.get('method', ''), row.get('render_mode', ''))
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for (method, render_mode), group_rows in sorted(groups.items()):
        out = {'method': method, 'render_mode': render_mode, 'n': len(group_rows)}
        for field in NUMERIC_FIELDS:
            values = [_numeric(row.get(field)) for row in group_rows]
            values = [v for v in values if v is not None]
            if values:
                out[f'{field}_mean'] = statistics.mean(values)
                out[f'{field}_std'] = statistics.pstdev(values) if len(values) > 1 else 0.0
            else:
                out[f'{field}_mean'] = ''
                out[f'{field}_std'] = ''
        summary_rows.append(out)
    return summary_rows


def write_markdown(path, rows):
    fields = ['scene', 'method', 'seed', 'render_mode', 'PSNR', 'SSIM', 'LPIPS', 'status']
    lines = [
        '| ' + ' | '.join(fields) + ' |',
        '| ' + ' | '.join(['---'] * len(fields)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(str(row.get(field, '')) for field in fields) + ' |')
    path.write_text('\n'.join(lines) + '\n')


def collect_rows(inputs, strict=False):
    rows = []
    for path in inputs:
        rows.extend(read_result_file(path, strict=strict))
    return rows


def _merge_key(row):
    return (
        str(row.get('scene', '')),
        str(row.get('method', '')),
        str(row.get('seed', '')),
        str(row.get('render_mode', '')),
    )


def _compatible(metric_row, meta_row):
    for field in ('scene', 'method', 'seed', 'render_mode'):
        left = str(metric_row.get(field, ''))
        right = str(meta_row.get(field, ''))
        if left and right and left != right:
            return False
    return True


def merge_train_meta(rows, train_meta_inputs, strict=False):
    if not train_meta_inputs:
        return rows

    meta_rows = collect_rows(train_meta_inputs, strict=strict)
    if not rows:
        return meta_rows

    unused = list(meta_rows)
    for row in rows:
        match = None
        for meta in unused:
            if _merge_key(row) == _merge_key(meta) or _compatible(row, meta):
                match = meta
                break
        if match is None:
            continue
        for field in OUTPUT_FIELDS:
            if field in ('status', 'source_path'):
                continue
            if row.get(field) in ('', None) and match.get(field) not in ('', None):
                row[field] = match[field]
        row['source_path'] = f"{row.get('source_path', '')};{match.get('source_path', '')}"
        unused.remove(match)

    rows.extend(unused)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Export LOM ablation result tables from real JSON/CSV outputs.')
    parser.add_argument('--inputs', nargs='+', required=True,
                        help='result JSON/CSV files to aggregate')
    parser.add_argument('--train_meta_inputs', nargs='*', default=None,
                        help='optional train_meta.json files to merge with metric rows')
    parser.add_argument('--output_dir', type=str, default='tables',
                        help='directory for generated CSV/Markdown tables')
    parser.add_argument('--strict', action='store_true',
                        help='fail if any input result file is missing')
    args = parser.parse_args()

    rows = collect_rows(args.inputs, strict=args.strict)
    rows = merge_train_meta(rows, args.train_meta_inputs, strict=args.strict)
    output_dir = Path(args.output_dir)
    write_csv(output_dir / 'per_scene_results.csv', rows, OUTPUT_FIELDS)

    summary_rows = build_summary(rows)
    summary_fields = ['method', 'render_mode', 'n']
    for field in NUMERIC_FIELDS:
        summary_fields.extend([f'{field}_mean', f'{field}_std'])
    write_csv(output_dir / 'summary_mean_std.csv', summary_rows, summary_fields)
    write_markdown(output_dir / 'table_markdown.md', rows)

    print(f'Wrote {output_dir / "per_scene_results.csv"}')
    print(f'Wrote {output_dir / "summary_mean_std.csv"}')
    print(f'Wrote {output_dir / "table_markdown.md"}')


if __name__ == '__main__':
    main()
