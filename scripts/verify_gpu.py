"""Verify CUDA execution and record the GPU training environment."""
import argparse
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('TensorFlow cannot see a GPU; install requirements-gpu.txt and check CUDA libraries')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    with tf.device('/GPU:0'):
        result = tf.matmul(tf.ones((256, 256)), tf.ones((256, 256)))
    if 'GPU:0' not in result.device or float(result[0, 0]) != 256.0:
        raise RuntimeError('CUDA matrix multiplication verification failed')
    data = dict(python=platform.python_version(), tensorflow=tf.__version__,
                gpus=[dict(name=gpu.name, **tf.config.experimental.get_device_details(gpu)) for gpu in gpus],
                matrix_device=result.device, matrix_result=float(result[0, 0]),
                build=tf.sysconfig.get_build_info(),
                nvidia_smi=subprocess.check_output(['nvidia-smi'], text=True),
                packages=sorted(f'{d.name}=={d.version}' for d in distributions()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print(f'GPU verified: {data["gpus"]}; matrix device: {result.device}', flush=True)


if __name__ == '__main__':
    main()
