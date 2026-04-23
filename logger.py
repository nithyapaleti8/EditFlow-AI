import logging
import sys
import os
import time

# Global Run ID for session isolation
RUN_ID = f"run_{int(time.time())}"

def get_run_id():
    return RUN_ID


class SafeStreamHandler(logging.StreamHandler):
    """
    Windows cp1252-safe console handler.
    Replaces Unicode chars that crash on Windows consoles instead of throwing.
    Arrow -> ASCII, etc. File log (UTF-8) is unaffected.
    """
    REPLACEMENTS = {
        '\u2192': '->',   # ->
        '\u2190': '<-',   # <-
        '\u2713': 'OK',   # checkmark
        '\u2717': 'FAIL', # cross
        '\u2026': '...',  # ellipsis
        '\u2014': '--',   # em dash
        '\u2013': '-',    # en dash
    }

    def emit(self, record):
        try:
            msg = self.format(record)
            for char, repl in self.REPLACEMENTS.items():
                if char in msg:
                    msg = msg.replace(char, repl)
            try:
                enc = getattr(self.stream, 'encoding', None) or 'utf-8'
                msg = msg.encode(enc, errors='replace').decode(enc)
            except Exception:
                msg = msg.encode('ascii', errors='replace').decode('ascii')
            self.stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


def setup_logger(name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt_file    = logging.Formatter(
        f'%(asctime)s - [{RUN_ID}] - %(name)s - %(levelname)s - %(message)s')
    fmt_console = logging.Formatter(f'[{RUN_ID}] %(levelname)s: %(message)s')

    # File handler: always UTF-8, no Windows encoding issues
    try:
        fh = logging.FileHandler('app.log', mode='a', encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt_file)
        logger.addHandler(fh)
    except Exception:
        pass

    # Console handler: Windows-safe
    ch = SafeStreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt_console)
    logger.addHandler(ch)

    return logger