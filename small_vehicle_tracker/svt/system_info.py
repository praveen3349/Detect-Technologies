import platform
import re


def cpu_name():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def memory_gb():
    try:
        with open("/proc/meminfo") as handle:
            match = re.search(r"MemTotal:\s+(\d+)", handle.read())
            if match:
                return round(int(match.group(1)) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


def hardware_report():
    report = {"cpu": cpu_name(), "ram_gb": memory_gb(), "platform": platform.platform(), "gpu": None}
    try:
        import torch

        report["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"] = f"{props.name} ({props.total_memory / 1024 ** 3:.1f} GB)"
    except ImportError:
        report["torch"] = None
    return report
