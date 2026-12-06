"""Single-instance desktop entry point; no Gradio imports until the port is checked."""
import argparse
import errno
import fcntl
import json
from pathlib import Path
import socket
import sys
import time
import urllib.error
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parents[1]


def is_studio(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/config',timeout=1) as response:
            config=json.load(response)
        return any(component.get('props',{}).get('elem_id')=='body-studio-header' for component in config.get('components',[]))
    except (OSError, ValueError, urllib.error.URLError):
        return False


def open_studio(port):
    print(f'Studio is already running: http://127.0.0.1:{port}',flush=True)
    webbrowser.open(f'http://127.0.0.1:{port}')


def check_port(port):
    # Gradio masks bind permission errors as "Cannot find empty port".
    # Check the real OS error before importing or constructing either UI.
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1',port))


def main(argv=None):
    parser=argparse.ArgumentParser(description='Open the main Studio interface')
    parser.add_argument('--port',type=int,default=7861)
    args=parser.parse_args(argv)
    if not 1<=args.port<=65535:parser.error('port must be between 1 and 65535')
    folder=ROOT/'analysis/studio';folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'studio_{args.port}.lock').open('a+') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            for _ in range(30):
                if is_studio(args.port):
                    open_studio(args.port);return 0
                time.sleep(.5)
            print('Studio is already starting. Wait a moment and open its browser tab.',file=sys.stderr)
            return 1
        if is_studio(args.port):
            open_studio(args.port);return 0
        try:
            check_port(args.port)
        except OSError as error:
            if error.errno in (errno.EACCES,errno.EPERM):
                print(f'Cannot start Studio on port {args.port}: this environment denies local network listening ({error.strerror}). No Gradio server was started.',file=sys.stderr)
            elif error.errno==errno.EADDRINUSE:
                print(f'Port {args.port} is occupied by another application, not this Studio. Close that application before reopening Studio. No process was stopped.',file=sys.stderr)
            else:
                print(f'Cannot start Studio on port {args.port}: {error}',file=sys.stderr)
            return 1
        sys.path.insert(0,str(ROOT/'studio'))
        import interface
        print(f'Starting one Studio server at http://127.0.0.1:{args.port}',flush=True)
        try:
            interface.launch(port=args.port)
        except OSError as error:
            print(f'Studio startup failed: {error}. No second interface was launched.',file=sys.stderr)
            return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
