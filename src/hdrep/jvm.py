"""Pengelolaan JVM untuk python-weka-wrapper3."""

from contextlib import contextmanager


@contextmanager
def weka_jvm(max_heap_size: str = "2g"):
    """Menyalakan JVM sekali, lalu mematikannya saat keluar dari blok with.

    JPype tidak bisa menyalakan ulang JVM dalam satu proses Python, jadi
    gunakan satu blok ini per skrip.
    """
    import weka.core.jvm as jvm

    jvm.start(packages=False, max_heap_size=max_heap_size)
    try:
        yield
    finally:
        jvm.stop()


def weka_version() -> str:
    import jpype

    return str(jpype.JClass("weka.core.Version").VERSION)


def java_version() -> str:
    import jpype

    system = jpype.JClass("java.lang.System")
    return f"{system.getProperty('java.vendor')} {system.getProperty('java.version')}"
