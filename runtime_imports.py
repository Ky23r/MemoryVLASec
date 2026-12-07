"""Resolve method overrides against one shared copy of unchanged Python code."""
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ('dropvla', 'dropvla_two_triggers')
_active = None


def search_roots(method, package):
    runtime = ROOT / 'attacks' / method
    bases = [runtime]
    if method == 'dropvla_two_triggers':
        bases.append(ROOT / 'attacks/dropvla')
    bases.append(ROOT)
    if package in ('vla', 'prismatic', 'action_model'):
        return [base / 'models/core' / package for base in bases]
    return [base / package for base in bases]


class MethodImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        method, name = _active, fullname
        if method is None:
            for candidate in METHODS:
                prefix = 'attacks.' + candidate
                if fullname == prefix:
                    directory = ROOT / 'attacks' / candidate
                    fallback = ROOT / 'attacks/dropvla'
                    directories = list(dict.fromkeys([directory, fallback]))
                    return self.package(fullname, directories)
                if fullname.startswith(prefix + '.'):
                    method, name = candidate, fullname[len(prefix) + 1:]
                    break
        if method is None:
            return None
        parts = name.split('.')
        if parts[0] not in ('attacks', 'models', 'utils', 'vla', 'prismatic', 'action_model'):
            return None
        directories = [base.joinpath(*parts[1:]) for base in search_roots(method, parts[0])]
        # Python prefers a package to a same-named module at each search entry.
        for directory in directories:
            if (directory / '__init__.py').is_file():
                return self.package(fullname, directories)
            module = directory.with_suffix('.py')
            if module.is_file():
                return importlib.util.spec_from_file_location(fullname, module)
        if any(directory.is_dir() for directory in directories):
            return self.package(fullname, directories)
        return None

    @staticmethod
    def package(fullname, directories):
        paths = [str(directory) for directory in directories if directory.is_dir()]
        for directory in directories:
            initializer = directory / '__init__.py'
            if initializer.is_file():
                return importlib.util.spec_from_file_location(fullname, initializer,
                                                             submodule_search_locations=paths)
        spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
        spec.submodule_search_locations = paths
        return spec


def install():
    if not any(isinstance(finder, MethodImports) for finder in sys.meta_path):
        sys.meta_path.insert(0, MethodImports())


def activate_runtime(method_root):
    global _active
    method = Path(method_root).name
    if method not in METHODS:
        raise ValueError(f'Unknown method runtime: {method}')
    if _active not in (None, method):
        raise RuntimeError('Different method runtimes require separate Python processes')
    _active = method
    install()


def source_file(method_root, relative):
    """Return the actual file supplying a method's logical source path."""
    method_root = Path(method_root)
    relative = Path(relative)
    bases = [method_root]
    if method_root.name == 'dropvla_two_triggers':
        bases.append(ROOT / 'attacks/dropvla')
    bases.append(ROOT)
    for base in bases:
        candidate = base / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(method_root / relative)


def run_method(method):
    runtime = ROOT / 'attacks' / method
    activate_runtime(runtime)
    source = source_file(runtime, 'runtime.py')
    spec = importlib.util.spec_from_file_location('_dropvla_runtime', source)
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    implementation.main()
