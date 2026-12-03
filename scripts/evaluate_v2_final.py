"""Run or resume the one-time, fixed-config final blind evaluation."""
import argparse
import fcntl
from pathlib import Path
from hashlib import sha256
from vocabulary_ranking.v2.final_evaluation import run, verify_results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--verify-results',action='store_true',help='Reconstruct completed metrics; no model inference')
    args=parser.parse_args()
    if args.resume and args.verify_results:parser.error('Choose resume or verification')
    # Process lock lives outside protected/output artifacts and survives crashes.
    name=sha256(str(Path.cwd().resolve()).encode()).hexdigest()
    with Path('/tmp', 'vocabulary-final-evaluation-'+name+'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The one-time final evaluation is already running') from exc
        if args.verify_results:verify_results()
        else:run(resume=args.resume)


if __name__=='__main__':
    main()
