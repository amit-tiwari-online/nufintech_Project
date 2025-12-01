"""Setup script for ai-trade-model package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ai-trade-model",
    version="1.0.0",
    author="Trade Loss Prediction Team",
    author_email="team@example.com",
    description="AI/ML system for trade loss prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourorg/ai-trade-model",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
)
