import logging
from chatterbox_vllm.common.logging.logger import setup_logger, set_vllm_logging_level


def test_setup_logger_returns_named_logger_no_duplicate_handlers():
    log = setup_logger("chatterbox_test_logger", logging.INFO)
    assert log.name == "chatterbox_test_logger"
    assert log.propagate is False
    n = len(log.handlers)
    # idempotent: calling again must not stack handlers
    setup_logger("chatterbox_test_logger", logging.INFO)
    assert len(log.handlers) == n
    set_vllm_logging_level(logging.WARNING)  # must not raise
