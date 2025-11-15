"""Setup script for Customer Complaint Text Analysis project.

Author: Farhad Hassani
"""


from pathlib import Path

from setuptools import find_packages, setup

readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = [
        line.strip()
        for line in requirements_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="customer-complaint-analysis",
    version="1.0.0",
    description="NLP pipeline for analyzing CFPB customer complaint narratives",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Data Science Team",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests", "tests.*", "notebooks", "notebooks.*"]),
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "ruff>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "run-pipeline=scripts.run_full_pipeline:main",
            "predict-complaint=scripts.predict:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)

