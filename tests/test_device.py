from anima_whippet.device import get_device_info


def test_cpu_backend_is_explicit():
    info = get_device_info("cpu")
    assert info.backend == "cpu"
    assert info.requested == "cpu"
