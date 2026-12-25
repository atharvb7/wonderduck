"""All skills in one continuous take: walk to the ball, kick, dance, get knocked over, stand up, walk on.
    python demo.py out.mp4"""
import math, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont
import duck_sim as D

F = lambda n: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", n)
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi

class Show:
    def __init__(self, out, seed=1):
        self.s = D.DuckSim(seed=seed, extra_mass=0.13); self.s.reset(ball=(1.0, -0.083)); self.s.renderer()
        self.w = imageio.get_writer(out, fps=25, quality=8); self.i = 0; self.cam = [135, -12, 1.2]; self.goal = list(self.cam); self.look = None; self.font = F(34)
    slow = False
    WALK = "walkreal" if os.path.exists(os.path.join(D.POL, D.FILES["walkreal"])) else "walk"
    def step(self, skill, cmd=(0, 0, 0), text=""):
        if skill == "recover": word = self.s.recover_step()
        else: self.s.step(self.WALK if skill == "walk" else skill, cmd); word = ""
        self.i += 1
        if self.slow or self.i % 2 == 0: self.film(text + (": " + word if word and word != "up" else ""))
        return word
    def film(self, text):
        self.cam = [c + (g - c) * 0.04 for c, g in zip(self.cam, self.goal)]
        im = Image.fromarray(self.s.frame(*self.cam, look=self.look and self.look())); d = ImageDraw.Draw(im)
        if text:
            x = d.textbbox((0, 0), text, font=self.font)[2]; d.rounded_rectangle((32, 28, 64 + x, 82), 14, fill=(25, 32, 48)); d.text((48, 34), text, font=self.font, fill=(255, 255, 255))
        self.w.append_data(np.asarray(im))
    def run(self, skill, sec, cmd=(0, 0, 0), text=""):
        for _ in range(int(sec * 50)): self.step(skill, cmd, text)
    def go(self, x, y, yaw, text, limit=25):
        """walk to a pose: steer onto the line through the goal, creep in, square up."""
        for k in range(int(limit * 50)):
            p = self.s.pos; e = np.array([x, y]) - p[:2]; c, n = math.cos(yaw), math.sin(yaw)
            fwd, side = c * e[0] + n * e[1], -n * e[0] + c * e[1]; h = wrap(yaw - self.s.yaw)
            # commands below ~0.08 m/s only make it march on the spot: creep at a minimum speed and stop dead at the goal
            near = abs(fwd) < .05
            if abs(fwd) < .008 and abs(h) < .10: return True, side
            aim = 0 if near else np.clip(3.5 * side / max(fwd, .15), -.7, .7)
            vx = np.sign(fwd) * np.clip(1.2 * abs(fwd), .09, .22)
            self.step("walk", (vx, 0 if near else np.clip(2.5 * side, -.1, .1), np.clip(2.5 * (h + aim), -.8, .8)), text)
        return False, side
    def getup(self, text, limit=25):
        t = self.s.t
        while self.s.t - t < limit:
            if self.step("recover", text=text) == "up": return True, round(self.s.t - t, 1)
        return False, limit

if __name__ == "__main__":
    a = Show(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1); s = a.s
    a.run("walk", 1.2, text="Duck13, new design")
    b = s.ball; ok, side = a.go(b[0] - D.S.BALL_XY[0], b[1] - D.S.BALL_XY[1], 0, "1  Walk to the ball")
    a.run("walk", .8, text="1  Walk to the ball"); r = s.ball[:2] - s.pos[:2]; print(f"at the ball: reached {ok}, ball at {r.round(3)} (wanted {D.S.BALL_XY}), heading {math.degrees(s.yaw):.0f} deg")
    b = s.ball; p0 = s.pos; a.goal = [118, -12, 1.55]; a.look = lambda: [p0[0] + .55, p0[1], .13]        # camera waits ahead
    a.run("walk", 1.4, text="2  Kick"); a.slow = True; a.run("kick", 1.5, text="2  Kick  (half speed)"); a.slow = False
    a.run("kick", 1.6, text="2  Kick"); a.look = None; print("ball rolled", (s.ball - b)[:2].round(2), "standing", s.is_standing())
    a.run("walk", .6); a.goal = [170, -8, .85]; a.run("dance", D.S.DANCE.T, text="3  Dance"); print("after dance upright", round(s.up, 3))
    a.run("walk", 1.0); a.goal = [120, -12, 1.15]
    for push, n in ((2.2, "forward"), (-2.7, "backward")):
        a.run("walk", 1.5, (.15, 0, 0), "4  Knocked over"); c, k = math.cos(s.yaw), math.sin(s.yaw); s.shove(vx=.6 * push * c, vy=.6 * push * k, wy=2.2 * push)
        for _ in range(60): a.step("walk", text="4  Knocked over")
        print("knocked", n, "upness", round(s.up, 2)); print("stood up again:", a.getup("4  Gets up")); a.run("walk", .8)
    a.run("walk", 4, (.22, 0, .3), "5  And off again"); a.w.close(); print("end upright", round(s.up, 3), "seconds", round(s.t, 1))
