"""Duck13's little dance: 16 beats at 100 bpm (9.6 s), loops cleanly.

beats 0-4   bounce and nod, looking left and right
beats 4-8   sway from side to side, head swinging the other way
beats 8-12  tap: left foot, right foot, left, right
beats 12-14 twist
beats 14-16 deep curtsy with the head up, then back to standing
"""
import numpy as np

import build13 as B

HOME = {f"{s}_{j}": B.HOME[j] for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")}
HOME.update({j: B.HOME[j] for j in ("neck_pitch", "head_pitch", "head_yaw")})


class DanceRef:
    beat, dt = 0.6, 0.02

    def __init__(self):
        self.T = 16 * self.beat
        self.n = int(round(self.T / self.dt))

    def at(self, t):
        """joint offsets from HOME and which feet are down (left, right) at time t."""
        b = (t / self.beat) % 16
        q = {k: 0.0 for k in HOME}
        feet = [1.0, 1.0]

        def squat(a, sides=("left", "right")):
            for s in sides:
                q[f"{s}_hip_pitch"] -= a; q[f"{s}_knee"] += 2 * a; q[f"{s}_ankle"] -= a

        def both(j, a):
            q[f"left_{j}"] += a; q[f"right_{j}"] += a

        s1, s2 = np.sin(np.pi * b), np.sin(2 * np.pi * b)
        hump = 0.5 * (1 - np.cos(2 * np.pi * b))              # one bump per beat
        if b < 4:
            squat(0.17 * s2); q["head_pitch"] += 0.25 * s2; q["head_yaw"] += 0.45 * s1
        elif b < 8:
            both("hip_roll", 0.16 * s1); squat(0.06 * hump)
            q["head_yaw"] -= 0.55 * s1; q["neck_pitch"] += 0.10 * hump
        elif b < 12:
            k = int(b) - 8; side = k % 2                      # 0 left foot up, 1 right foot up
            s = ("left", "right")[side]
            squat(0.17 * hump, (s,)); squat(-0.10 * hump, (("right", "left")[side],))
            both("hip_roll", (0.09 if side == 0 else -0.09) * hump)
            q["head_yaw"] += (0.4 if side == 0 else -0.4) * hump; q["head_pitch"] += 0.12 * hump
            if 0.28 < b % 1 < 0.72:
                feet[side] = 0.0
        elif b < 14:
            both("hip_yaw", 0.22 * s1); squat(0.10 * s2); q["head_yaw"] -= 0.5 * s1
        else:
            e = np.sin(np.pi * (b - 14) / 2) ** 2
            up = np.sin(np.pi * min(b - 14, 1.0)) ** 2 if b < 15 else 0.0
            squat(0.18 * e - 0.28 * up * (1 - e)); q["neck_pitch"] += 0.20 * e; q["head_pitch"] -= 0.45 * e
            q["head_yaw"] += 0.25 * e * np.sin(4 * np.pi * b)
        return q, feet

    def table(self, joints):
        return np.array([[HOME[j] + self.at(i * self.dt)[0][j] for j in joints] for i in range(self.n)])

    def feet_table(self):
        return np.array([self.at(i * self.dt)[1] for i in range(self.n)])
