"""The installation's Agent token file.

The Agent writes the token at startup (routes.ensure_token) and every client presents
it as a Bearer token. The launcher reads the same file to offer a copy button, so the
path and the safety checks live here once: a reader that disagreed with the writer
about what a valid file is would hand out a credential the Agent refuses.
"""
import os
import stat
from pathlib import Path

TOKEN_MIN = 32
TOKEN_MAX = 128
TOKEN_CHARS = frozenset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_')


def token_path(root):
    return Path(root) / 'agent' / 'token'


def read_token(root):
    """The token already written for this installation; '' when there is none.

    Only a private regular file holding 32-128 token characters counts. A link, a
    directory or another owner's file is not what ensure_token writes, so it is
    reported as missing instead of copied as if it were a working credential.
    """
    path = token_path(root)
    try:
        info = path.lstat()
    except OSError:
        return ''
    if not stat.S_ISREG(info.st_mode) or (os.name == 'posix' and info.st_uid != os.getuid()):
        return ''
    try:
        with path.open('rb') as stream:
            data = stream.read(TOKEN_MAX + 2)
    except OSError:
        return ''
    try:
        value = data.decode('ascii').strip()
    except UnicodeDecodeError:
        return ''
    if not TOKEN_MIN <= len(value) <= TOKEN_MAX:
        return ''
    return value if set(value) <= TOKEN_CHARS else ''
