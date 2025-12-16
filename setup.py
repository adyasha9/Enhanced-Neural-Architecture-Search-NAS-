from setuptools import setup, find_packages

setup(
    name="nas_llava",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "torch",
        "torchvision",
        "pyyaml",
        "wandb",
    ],
)
