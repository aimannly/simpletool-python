import os
import re
from setuptools import setup, find_packages


def read_version() -> str:
    """Read package version from simpletool/_version.py without modifying source files."""
    version_path = os.path.join(os.path.dirname(__file__), "simpletool", "_version.py")
    with open(version_path, "r", encoding="utf-8") as f:
        content = f.read()
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', content, re.MULTILINE)
    if not match:
        raise RuntimeError("Unable to find __version__ in simpletool/_version.py")
    return match.group(1)


def read_long_description() -> str:
    readme_path = os.path.join(os.path.dirname(__file__), "README.md")
    with open(readme_path, "r", encoding="utf-8") as f:
        return f.read()


OPENAI_DEPS = ["openai>=1.66.0"]
ANTHROPIC_DEPS = ["anthropic>=0.40.0"]
GEMINI_DEPS = ["google-genai>=1.0.0"]
OLLAMA_DEPS = ["ollama>=0.4.0"]
MCP_DEPS = ["mcp>=2.0.0,<3"]

setup(
    name="simpletool",
    version=read_version(),
    description="Lightweight Python framework for type-safe synchronous and asynchronous tools",
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/aimannly/simpletool-python",
    project_urls={
        "Source": "https://github.com/aimannly/simpletool-python",
        "Issues": "https://github.com/aimannly/simpletool-python/issues",
    },
    author="Artur Zdolinski",
    author_email="contact@nchekwa.com",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=["simpletool", "simpletool.*"]),
    install_requires=[
        "pydantic>=2.10.4",
        "psutil>=5.9.0",
        "typing-extensions",
    ],
    extras_require={
        "openai": OPENAI_DEPS,
        "anthropic": ANTHROPIC_DEPS,
        "gemini": GEMINI_DEPS,
        "ollama": OLLAMA_DEPS,
        "mcp": MCP_DEPS,
        "all-providers": OPENAI_DEPS + ANTHROPIC_DEPS + GEMINI_DEPS + OLLAMA_DEPS,
    },
    include_package_data=True,
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    zip_safe=False,
)
