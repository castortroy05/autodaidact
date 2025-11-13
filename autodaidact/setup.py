from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()
    # Filter out comments and empty lines
    requirements = [r.strip() for r in requirements if r.strip() and not r.startswith("#")]

setup(
    name="autodaidact",
    version="0.1.0",
    author="Antony Lockhart",
    author_email="44813655+castortroy05@users.noreply.github.com",
    description="An autodidactic AI system integrating RL, ensemble learning, and LLMs",
    long_description=open("README.md").read() if __file__ != "<stdin>" else "",
    long_description_content_type="text/markdown",
    url="https://github.com/castortroy05/autodaidact",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "autodaidact=autolearn.envs.autolearn_env:main_menu",
        ],
    },
)
