"""Run independent synthetic checks without a deployed model or dataset."""

import check_limits
import check_panels
import check_screen

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("disable -O for checks")
    check_limits.check()
    check_screen.check()
    check_panels.check()
