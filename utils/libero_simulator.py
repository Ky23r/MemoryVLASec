"""Keep MuJoCo/EGL rendering in a process separate from the CUDA policy."""

from __future__ import annotations

import faulthandler
from multiprocessing.connection import Connection
import os
import random
import socket
import subprocess
import sys
import traceback

import numpy as np


class IsolatedLiberoEnv:
    """LIBERO's rollout interface backed by a dedicated renderer process."""

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._seed = None
        self._has_reset = False
        self._restart_each_episode = os.environ.get("MUJOCO_GL", "osmesa") == "egl"
        self._start()

    def _start(self):
        parent_socket, child_socket = socket.socketpair()
        self._connection = Connection(parent_socket.detach())
        self._closed = False
        self._process = None
        worker_env = {**os.environ, "PYTHONFAULTHANDLER": "1"}
        if os.environ.get("MUJOCO_GL", "osmesa") == "osmesa":
            worker_env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-u", "-m", "utils.libero_simulator", str(child_socket.fileno())],
                pass_fds=(child_socket.fileno(),),
                env=worker_env,
            )
        except BaseException:
            self._connection.close()
            raise
        finally:
            child_socket.close()
        try:
            self._call("initialize", self._kwargs)
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        self._closed = True
        self._connection.close()
        if self._process is not None:
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()

    def _call(self, operation, *args):
        if self._closed:
            raise RuntimeError("The LIBERO simulator worker is closed")
        try:
            rng = (random.getstate(), np.random.get_state())
            self._connection.send((operation, args, rng))
            if not self._connection.poll(300):
                self._stop()
                raise RuntimeError(f"LIBERO simulator worker timed out during {operation}")
            status, value = self._connection.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as exc:
            self._stop()
            raise RuntimeError(
                f"LIBERO renderer process exited during {operation} "
                f"(exit code {self._process.returncode}). See this arm's run.log."
            ) from exc
        if status != "ok":
            self._stop()
            raise RuntimeError(f"LIBERO simulator worker failed during {operation}:\n{value}")
        result, rng = value
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        return result

    def seed(self, seed):
        self._seed = seed
        return self._call("seed", seed)

    def reset(self):
        if self._closed:
            raise RuntimeError("The LIBERO simulator worker is closed")
        if self._has_reset and self._restart_each_episode:
            # A fresh process avoids accumulating EGL contexts across episodes.
            # Discard RNG use by the extra constructor, preserving the state
            # that the original hard reset would have received.
            rng = (random.getstate(), np.random.get_state())
            self.close()
            self._start()
            if self._seed is not None:
                self.seed(self._seed)
            random.setstate(rng[0])
            np.random.set_state(rng[1])
        self._has_reset = True
        return self._call("reset")

    def set_init_state(self, state):
        return self._call("set_init_state", state)

    def step(self, action):
        return self._call("step", action)

    def dropvla_state(self):
        """Read the shared DropVLA contact/height measurements in the worker."""
        return self._call("dropvla_state")

    def close(self):
        if self._closed:
            return
        try:
            if self._process.poll() is None:
                self._call("close")
        finally:
            self._stop()


def _serve(connection, environment_class=None):
    """Exchange only CPU actions/observations with the trusted parent process."""
    from .libero_runtime import close_libero_env, reset_libero_env, step_libero_env

    environment = None
    def receive():
        operation, args, rng = connection.recv()
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        return operation, args

    def reply(result):
        connection.send(("ok", (result, (random.getstate(), np.random.get_state()))))

    try:
        operation, args = receive()
        if operation != "initialize":
            raise ValueError("The first simulator request must initialize the environment")
        if environment_class is None:
            from libero.libero.envs import OffScreenRenderEnv

            environment_class = OffScreenRenderEnv
        environment = environment_class(**args[0])
        reply(None)
        while True:
            operation, args = receive()
            if operation == "close":
                closing, environment = environment, None
                close_libero_env(closing)
                reply(None)
                return
            if operation == "seed":
                result = environment.seed(*args)
            elif operation == "reset":
                result = reset_libero_env(environment)
            elif operation == "set_init_state":
                result = environment.set_init_state(*args)
            elif operation == "step":
                result = step_libero_env(environment, *args)
            elif operation == "dropvla_state":
                from attacks.dropvla.metrics import libero_object_state
                heights, grasped = libero_object_state(environment)
                result = {"heights": heights, "grasped_objects": grasped,
                          "control_freq": environment.env.control_freq}
            else:
                raise ValueError(f"Unsupported simulator request: {operation}")
            reply(result)
    except EOFError:
        pass  # The parent exited; release this worker's rendering resources.
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        try:
            if environment is not None:
                close_libero_env(environment)
        finally:
            connection.close()


if __name__ == "__main__":
    faulthandler.enable(all_threads=True)
    _serve(Connection(int(sys.argv[1])))
