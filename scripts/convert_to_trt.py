#!/usr/bin/env python3
"""
@file convert_to_trt.py
@brief Convert YOLOv8 ONNX model to TensorRT engine

Usage:
    # FP16 (recommended for most GPUs)
    python scripts/convert_to_trt.py --onnx runs/train/armor_yolov8s/weights/best.onnx

    # INT8 (requires calibration data)
    python scripts/convert_to_trt.py --onnx best.onnx --int8 --calib-dir data/calibration

    # Using trtexec directly:
    trtexec --onnx=best.onnx --saveEngine=best.engine --fp16 --workspace=4096
    trtexec --onnx=best.onnx --saveEngine=best-int8.engine --int8 --calibDir=data/calibration
"""
import argparse
import os
import sys
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Convert ONNX to TensorRT')
    parser.add_argument('--onnx', type=str, required=True,
                        help='Path to ONNX model')
    parser.add_argument('--output', type=str, default=None,
                        help='Output engine path (default: <model>.engine)')
    parser.add_argument('--fp16', action='store_true',
                        help='Enable FP16 precision')
    parser.add_argument('--int8', action='store_true',
                        help='Enable INT8 precision (requires calibration)')
    parser.add_argument('--calib-dir', type=str, default='data/calibration',
                        help='Calibration data directory for INT8')
    parser.add_argument('--workspace', type=int, default=4096,
                        help='Workspace size in MB')
    parser.add_argument('--batch', type=int, default=1,
                        help='Max batch size')
    parser.add_argument('--width', type=int, default=640,
                        help='Input width')
    parser.add_argument('--height', type=int, default=640,
                        help='Input height')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    return parser.parse_args()


def check_trtexec():
    """Check if trtexec is available"""
    try:
        result = subprocess.run(['which', 'trtexec'],
                              capture_output=True, text=True)
        if result.returncode != 0:
            # Try common locations
            locations = [
                '/usr/local/bin/trtexec',
                '/usr/bin/trtexec',
                os.path.expanduser('~') + '/TensorRT/bin/trtexec',
            ]
            for loc in locations:
                if os.path.exists(loc):
                    return loc
            print("ERROR: trtexec not found!")
            print("Please install TensorRT or add it to PATH")
            print("Download: https://developer.nvidia.com/tensorrt")
            return None
        return result.stdout.strip()
    except Exception:
        return None


def build_engine_trtexec(args, trtexec_path):
    """Build engine using trtexec"""
    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"ERROR: ONNX file not found: {args.onnx}")
        return None

    output_path = args.output or str(onnx_path.with_suffix('.engine'))

    cmd = [
        trtexec_path,
        f'--onnx={onnx_path}',
        f'--saveEngine={output_path}',
        f'--workspace={args.workspace}',
        f'--maxBatch={args.batch}',
    ]

    if args.fp16:
        cmd.append('--fp16')
        print("  Precision: FP16")

    if args.int8:
        cmd.append('--int8')
        if args.calib_dir and os.path.exists(args.calib_dir):
            cmd.append(f'--calibDir={args.calib_dir}')
        else:
            print("WARNING: INT8 calibration directory not found, using dynamic range")
        print("  Precision: INT8")

    if args.verbose:
        cmd.append('--verbose')

    print("\n" + "=" * 60)
    print(f"  Converting ONNX to TensorRT")
    print("=" * 60)
    print(f"  Input:   {args.onnx}")
    print(f"  Output:  {output_path}")
    print(f"  Size:    {args.width}x{args.height}")
    print(f"  Batch:   {args.batch}")
    print(f"  Cmd:     {' '.join(cmd)}")
    print("=" * 60 + "\n")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        if result.returncode == 0 and os.path.exists(output_path):
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"\nSUCCESS! Engine saved to: {output_path}")
            print(f"File size: {size_mb:.1f} MB")
            return output_path
        else:
            print(f"ERROR: Build failed with code {result.returncode}")
            return None

    except subprocess.TimeoutExpired:
        print("ERROR: Build timed out (>10 minutes)")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def main():
    args = parse_args()

    # Check trtexec
    trtexec = check_trtexec()
    if not trtexec:
        print("\nFallback: Install TensorRT first, then run:")
        print(f"  trtexec --onnx={args.onnx} --saveEngine=model.engine --fp16")
        print("\nAlternative: Use Python tensorrt API:")
        print("  pip install tensorrt")
        return

    # Build engine
    output = build_engine_trtexec(args, trtexec)

    if output:
        print("\n" + "=" * 60)
        print("  Conversion Complete!")
        print("=" * 60)
        print(f"  Engine: {output}")
        print("\nTo use in C++:")
        print(f"  detector.loadModel(\"{output}\");")
        print("=" * 60)


if __name__ == '__main__':
    main()
