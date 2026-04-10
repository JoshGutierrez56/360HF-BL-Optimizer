from setuptools import setup, find_packages
setup(
    name="360hf-bl-optimizer",
    version="0.1.0",
    description="Black-Litterman FF6 Optimizer + Brinson Attribution for 360 Huntington Fund",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
)
