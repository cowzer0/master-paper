

##### 1. logger
import logging

def get_logger(name: str = __name__, level: str = "INFO"):
    logger = logging.getLogger(name)
    if not logger.handlers:  # 중복 핸들러 방지
        logger.setLevel(level.upper())
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
