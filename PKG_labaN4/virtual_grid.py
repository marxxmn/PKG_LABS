import time
from raster_engine import RasterEngine


class VirtualGrid:
    def __init__(self, width: int = 41, height: int = 31):
        self.width = width
        self.height = height
        self.ox = width // 2
        self.oy = height // 2
        self.pixels: dict[tuple[int, int], float] = {}
        self.trace_log: list[tuple[int, int, float]] = []

    def clear(self) -> None:
        self.pixels.clear()
        self.trace_log.clear()

    def set_pixel(self, x: int, y: int, intensity: float = 1.0) -> None:
        if intensity <= 0.0:
            return
        val = min(1.0, max(0.0, intensity))
        prev = self.pixels.get((x, y), 0.0)
        if val > prev:
            self.pixels[(x, y)] = val
        self.trace_log.append((x, y, round(val, 2)))

    @staticmethod
    def _noop_pixel(x: int, y: int, intensity: float) -> None:
        pass

    def run_benchmark(self, iterations: int = 100000) -> dict[str, float]:
        results = {}
        tests = [
            ("Пошаговый", lambda: RasterEngine.step_by_step_line(-15, -10, 18, 12, self._noop_pixel)),
            ("ЦДА (DDA)", lambda: RasterEngine.dda_line(-15, -10, 18, 12, self._noop_pixel)),
            ("Брезенхем (линия)", lambda: RasterEngine.bresenham_line(-15, -10, 18, 12, self._noop_pixel)),
            ("Кастл-Питвей", lambda: RasterEngine.castle_pitteway_line(-15, -10, 18, 12, self._noop_pixel)),
            ("Сглаживание Ву", lambda: RasterEngine.wu_line(-15, -10, 18, 12, self._noop_pixel)),
            ("Брезенхем (окружн.)", lambda: RasterEngine.bresenham_circle(0, 0, 14, self._noop_pixel)),
        ]

        for name, func in tests:
            t0 = time.perf_counter()
            for _ in range(iterations):
                func()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results[name] = elapsed_ms

        return results
