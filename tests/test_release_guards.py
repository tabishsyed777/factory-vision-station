from unittest.mock import Mock

import pytest

from factory_vision.camera import OpenCVCameraSource


def test_disconnected_camera():
    source = OpenCVCameraSource.__new__(OpenCVCameraSource)
    source.capture = Mock()
    source.capture.read.return_value = (False, None)
    with pytest.raises(RuntimeError, match="Camera stopped"):
        source.read()
