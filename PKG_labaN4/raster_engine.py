import math
from typing import Callable

SetPixelCallback = Callable[[int, int, float], None]


class RasterEngine:
    @staticmethod
    def step_by_step_line(x0: int, y0: int, x1: int, y1: int, set_pixel: SetPixelCallback) -> None:
        if x0 == x1 and y0 == y1:
            set_pixel(x0, y0, 1.0)
            return

        dx = x1 - x0
        dy = y1 - y0

        if abs(dx) >= abs(dy):
            if x0 > x1:
                x0, y0, x1, y1 = x1, y1, x0, y0
                dx, dy = -dx, -dy
            k = dy / dx
            b = y0 - k * x0
            for x in range(x0, x1 + 1):
                y = round(k * x + b)
                set_pixel(x, y, 1.0)
        else:
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
                dx, dy = -dx, -dy
            k_inv = dx / dy
            b_inv = x0 - k_inv * y0
            for y in range(y0, y1 + 1):
                x = round(k_inv * y + b_inv)
                set_pixel(x, y, 1.0)

    @staticmethod
    def dda_line(x0: int, y0: int, x1: int, y1: int, set_pixel: SetPixelCallback) -> None:
        dx = x1 - x0
        dy = y1 - y0
        steps = max(abs(dx), abs(dy))

        if steps == 0:
            set_pixel(x0, y0, 1.0)
            return

        x_inc = dx / steps
        y_inc = dy / steps
        x = float(x0)
        y = float(y0)

        for _ in range(steps + 1):
            set_pixel(round(x), round(y), 1.0)
            x += x_inc
            y += y_inc

    @staticmethod
    def bresenham_line(x0: int, y0: int, x1: int, y1: int, set_pixel: SetPixelCallback) -> None:
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            set_pixel(x0, y0, 1.0)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    @staticmethod
    def wu_line(x0: int, y0: int, x1: int, y1: int, set_pixel: SetPixelCallback) -> None:
        if x0 == x1 and y0 == y1:
            set_pixel(x0, y0, 1.0)
            return

        steep = abs(y1 - y0) > abs(x1 - x0)
        if steep:
            x0, y0 = y0, x0
            x1, y1 = y1, x1
        if x0 > x1:
            x0, x1 = x1, x0
            y0, y1 = y1, y0

        dx = x1 - x0
        dy = y1 - y0
        gradient = dy / dx

        if steep:
            set_pixel(y0, x0, 1.0)
        else:
            set_pixel(x0, y0, 1.0)

        intery = y0 + gradient

        for x in range(x0 + 1, x1):
            iy = math.floor(intery)
            fp = intery - iy
            if steep:
                set_pixel(iy, x, 1.0 - fp)
                set_pixel(iy + 1, x, fp)
            else:
                set_pixel(x, iy, 1.0 - fp)
                set_pixel(x, iy + 1, fp)
            intery += gradient

        if steep:
            set_pixel(y1, x1, 1.0)
        else:
            set_pixel(x1, y1, 1.0)

    @staticmethod
    def castle_pitteway_line(x0: int, y0: int, x1: int, y1: int, set_pixel: SetPixelCallback) -> None:
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        if dx == 0 and dy == 0:
            set_pixel(x0, y0, 1.0)
            return

        if dx >= dy:
            a, b = dx - dy, dy
            step_d = (sx, 0)
            step_s = (sx, sy)
        else:
            a, b = dy - dx, dx
            step_d = (0, sy)
            step_s = (sx, sy)

        if b == 0:
            for _ in range(a + 1):
                set_pixel(x0, y0, 1.0)
                x0 += step_d[0]
                y0 += step_d[1]
            return

        if a == 0:
            for _ in range(b + 1):
                set_pixel(x0, y0, 1.0)
                x0 += step_s[0]
                y0 += step_s[1]
            return

        m1 = [step_d]
        m2 = [step_s]

        while a != b:
            if a > b:
                a -= b
                m2 = m1 + m2
            else:
                b -= a
                m1 = m2 + m1

        pattern = m2 + m1
        set_pixel(x0, y0, 1.0)
        for _ in range(a):
            for step in pattern:
                x0 += step[0]
                y0 += step[1]
                set_pixel(x0, y0, 1.0)

    @staticmethod
    def bresenham_circle(xc: int, yc: int, r: int, set_pixel: SetPixelCallback) -> None:
        if r <= 0:
            set_pixel(xc, yc, 1.0)
            return

        x = 0
        y = r
        d = 3 - 2 * r

        while x <= y:
            set_pixel(xc + x, yc + y, 1.0)
            set_pixel(xc - x, yc + y, 1.0)
            set_pixel(xc + x, yc - y, 1.0)
            set_pixel(xc - x, yc - y, 1.0)
            set_pixel(xc + y, yc + x, 1.0)
            set_pixel(xc - y, yc + x, 1.0)
            set_pixel(xc + y, yc - x, 1.0)
            set_pixel(xc - y, yc - x, 1.0)

            if d < 0:
                d = d + 4 * x + 6
            else:
                d = d + 4 * (x - y) + 10
                y -= 1
            x += 1
