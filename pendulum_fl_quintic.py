import argparse
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

try:
    import pybullet as p
except ImportError:
    p = None


@dataclass
class Params:
    # Основные параметры маятника и задачи
    dt: float = 1 / 240
    g: float = 10.0
    L: float = 0.8
    m: float = 1.0
    q0: float = 0.2
    qf: float = 1.2
    tf: float = 4.0
    total_time: float = 7.0
    kp: float = 80.0
    kd: float = 18.0


def quintic_trajectory(t: float, q0: float, qf: float, tf: float):
    # До начала и после конца перехода маятник стоит в нужной точке
    if t <= 0:
        return q0, 0.0, 0.0
    if t >= tf:
        return qf, 0.0, 0.0

    s = t / tf
    delta = qf - q0

    # Полином 5-й степени дает нулевые скорость и ускорение на концах
    h = 10 * s**3 - 15 * s**4 + 6 * s**5
    dh = 30 * s**2 - 60 * s**3 + 30 * s**4
    ddh = 60 * s - 180 * s**2 + 120 * s**3

    qd = q0 + delta * h
    dqd = delta * dh / tf
    ddqd = delta * ddh / (tf**2)
    return qd, dqd, ddqd


def control_law(q, dq, qd, dqd, ddqd, params: Params):
    # Ошибка по углу и скорости относительно заданной траектории
    e = q - qd
    de = dq - dqd

    # Виртуальное управление как для линейной системы второго порядка
    v = ddqd - params.kd * de - params.kp * e

    # Здесь компенсируется нелинейная часть маятника с sin(q)
    tau = params.m * params.L**2 * (v + params.g / params.L * np.sin(q))
    return float(tau), float(e)


def run_simulation(gui: bool, params: Params):
    if p is None:
        if gui:
            raise RuntimeError(
                "PyBullet не установлен, поэтому --gui не запустится. "
                "Можно запустить без --gui, тогда будет обычный расчет."
            )
        return run_numeric_simulation(params)

    mode = p.GUI if gui else p.DIRECT
    client = p.connect(mode)

    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
        p.resetDebugVisualizerCamera(
            cameraDistance=2.0,
            cameraYaw=45,
            cameraPitch=-25,
            cameraTargetPosition=[0, 0, 1.2],
        )

    p.setGravity(0, 0, -params.g)
    p.setTimeStep(params.dt)

    body = p.loadURDF("./simple.urdf.xml", useFixedBase=True)
    joint_index = 1

    for i in range(p.getNumJoints(body)):
        p.changeDynamics(body, i, linearDamping=0, angularDamping=0, jointDamping=0)

    # Ставим начальное положение и отключаем стандартный мотор PyBullet
    p.resetJointState(body, joint_index, targetValue=params.q0, targetVelocity=0.0)
    p.setJointMotorControl2(
        bodyIndex=body,
        jointIndex=joint_index,
        controlMode=p.VELOCITY_CONTROL,
        targetVelocity=0,
        force=0,
    )

    log_t, log_q, log_qd = [], [], []
    log_dq, log_dqd = [], []
    log_ddq, log_ddqd = [], []
    log_tau, log_err = [], []

    t = 0.0
    while t <= params.total_time:
        q, dq, *_ = p.getJointState(body, joint_index)

        # На каждом шаге считаем желаемое движение и нужный момент
        qd, dqd, ddqd = quintic_trajectory(t, params.q0, params.qf, params.tf)
        tau, err = control_law(q, dq, qd, dqd, ddqd, params)
        ddq = -(params.g / params.L) * np.sin(q) + tau / (params.m * params.L**2)

        p.setJointMotorControl2(
            bodyIndex=body,
            jointIndex=joint_index,
            controlMode=p.TORQUE_CONTROL,
            force=tau,
        )
        p.stepSimulation()

        log_t.append(t)
        log_q.append(q)
        log_qd.append(qd)
        log_dq.append(dq)
        log_dqd.append(dqd)
        log_ddq.append(ddq)
        log_ddqd.append(ddqd)
        log_tau.append(tau)
        log_err.append(err)

        if gui:
            time.sleep(params.dt)
        t += params.dt

    p.disconnect(client)
    return map(
        np.array,
        (log_t, log_q, log_qd, log_dq, log_dqd, log_ddq, log_ddqd, log_tau, log_err),
    )


def run_numeric_simulation(params: Params):
    q = params.q0
    dq = 0.0
    log_t, log_q, log_qd = [], [], []
    log_dq, log_dqd = [], []
    log_ddq, log_ddqd = [], []
    log_tau, log_err = [], []

    t = 0.0
    while t <= params.total_time:
        qd, dqd, ddqd = quintic_trajectory(t, params.q0, params.qf, params.tf)
        tau, err = control_law(q, dq, qd, dqd, ddqd, params)

        # Уравнение маятника, по нему считаем ускорение
        ddq = -(params.g / params.L) * np.sin(q) + tau / (params.m * params.L**2)

        log_t.append(t)
        log_q.append(q)
        log_qd.append(qd)
        log_dq.append(dq)
        log_dqd.append(dqd)
        log_ddq.append(ddq)
        log_ddqd.append(ddqd)
        log_tau.append(tau)
        log_err.append(err)

        # Простой численный шаг Эйлера
        dq += ddq * params.dt
        q += dq * params.dt
        t += params.dt

    return map(
        np.array,
        (log_t, log_q, log_qd, log_dq, log_dqd, log_ddq, log_ddqd, log_tau, log_err),
    )


def plot_results(t, q, qd, dq, dqd, ddq, ddqd, tau, err, output="result.png"):
    plt.figure(figsize=(10, 12))

    # Сравнение реального и заданного угла
    plt.subplot(5, 1, 1)
    plt.plot(t, q, label="q факт")
    plt.plot(t, qd, "--", label="q заданное")
    plt.ylabel("угол, рад")
    plt.grid(True)
    plt.legend()

    plt.subplot(5, 1, 2)
    plt.plot(t, dq, label="dq факт")
    plt.plot(t, dqd, "--", label="dq заданное")
    plt.ylabel("скорость, рад/с")
    plt.grid(True)
    plt.legend()

    plt.subplot(5, 1, 3)
    plt.plot(t, ddq, label="ddq факт")
    plt.plot(t, ddqd, "--", label="ddq заданное")
    plt.ylabel("ускорение, рад/с^2")
    plt.grid(True)
    plt.legend()

    plt.subplot(5, 1, 4)
    plt.plot(t, err, label="ошибка")
    plt.ylabel("ошибка, рад")
    plt.grid(True)
    plt.legend()

    plt.subplot(5, 1, 5)
    plt.plot(t, tau, label="момент")
    plt.xlabel("время, с")
    plt.ylabel("момент")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true", help="окно PyBullet")
    parser.add_argument("--q0", type=float, default=0.2, help="начальный угол, рад")
    parser.add_argument("--qf", type=float, default=1.2, help="конечный угол, рад")
    parser.add_argument("--tf", type=float, default=4.0, help="время перехода, с")
    args = parser.parse_args()

    params = Params(q0=args.q0, qf=args.qf, tf=args.tf)
    t, q, qd, dq, dqd, ddq, ddqd, tau, err = run_simulation(args.gui, params)
    print(f"итоговый q        = {q[-1]:.5f} рад")
    print(f"заданный q        = {qd[-1]:.5f} рад")
    print(f"ошибка в конце    = {err[-1]:.5e} рад")
    print(f"макс. |момент|    = {np.max(np.abs(tau)):.5f}")
    plot_results(t, q, qd, dq, dqd, ddq, ddqd, tau, err)


if __name__ == "__main__":
    main()
