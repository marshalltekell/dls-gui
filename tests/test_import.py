def test_import():
    import dls_gui
    assert dls_gui.__name__ == "dls_gui"


def test_gui_import():
    import pyqtgraph
    import PySide6
    assert PySide6.__name__ == "PySide6"
    assert pyqtgraph.__name__ == "pyqtgraph"
