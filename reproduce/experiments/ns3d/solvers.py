import torch
from torch.func import jvp, vjp


def conjugate_gradient(matvec, rhs, max_steps=30, rtol=1e-3):
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared_residual = residual.square().sum()
    initial_squared_residual = squared_residual.item()

    if initial_squared_residual == 0.0:
        return solution, 0

    for step in range(1, max_steps + 1):
        product = matvec(direction)
        curvature = (direction * product).sum()
        if not torch.isfinite(curvature).item() or curvature.item() <= 0:
            raise RuntimeError("CG encountered invalid curvature.")

        scale = squared_residual / curvature
        solution = solution + scale * direction
        residual = residual - scale * product
        next_squared_residual = residual.square().sum()

        if next_squared_residual.item() <= rtol**2 * initial_squared_residual:
            return solution, step

        direction = residual + (next_squared_residual / squared_residual) * direction
        squared_residual = next_squared_residual

    return solution, max_steps


@torch.no_grad()
def solve_full_t1_lm_to_target(initial, offsets, observed, damping, target):
    x = initial.detach().clone()
    accepted = 0
    total_cg_steps = 0

    def predict_t1(state):
        return forward_model(state, offsets)[:, 0]

    def measurement_rmse(residual):
        return residual.square().mean().sqrt().item() * velocity_scale

    for _ in range(max_iterations):
        prediction, pullback = vjp(predict_t1, x)
        residual = prediction - observed
        rmse = measurement_rmse(residual)
        if rmse <= target:
            return x, accepted, total_cg_steps, rmse

        objective = 0.5 * residual.square().sum()
        (gradient,) = pullback(residual)
        if gradient.square().sum().item() == 0.0:
            return x, accepted, total_cg_steps, rmse

        def normal_matvec(vector):
            _, j_vector = jvp(predict_t1, (x,), (vector,))
            (jt_j_vector,) = pullback(j_vector)
            return jt_j_vector + damping * vector

        direction, cg_steps = conjugate_gradient(normal_matvec, -gradient)
        total_cg_steps += cg_steps
        slope = (gradient * direction).sum()
        if slope.item() >= 0:
            return x, accepted, total_cg_steps, rmse

        alpha = 1.0
        for _ in range(max_backtracks + 1):
            trial = x + alpha * direction
            trial_residual = predict_t1(trial) - observed
            trial_objective = 0.5 * trial_residual.square().sum()

            if trial_objective <= objective + armijo_c * alpha * slope:
                x = trial
                accepted += 1
                rmse = measurement_rmse(trial_residual)
                if rmse <= target:
                    return x, accepted, total_cg_steps, rmse
                break

            alpha *= 0.5
        else:
            return x, accepted, total_cg_steps, rmse

    return x, accepted, total_cg_steps, rmse


def solve_dipg_to_target(initial, offsets, observed, reverse, target):
    x = initial.detach().clone()
    accepted = 0

    for _ in range(max_iterations):
        x_req = x.detach().requires_grad_(True)
        prediction = forward_model(x_req, offsets)
        residual = prediction[:, 0] - observed
        rmse = residual.detach().square().mean().sqrt().item() * velocity_scale

        if rmse <= target:
            return x, accepted, rmse

        objective = 0.5 * residual.square().mean()
        (gradient,) = torch.autograd.grad(objective, x_req)

        with torch.no_grad():
            alpha = alpha0
            for _ in range(max_backtracks + 1):
                corrected = torch.stack(
                    (prediction[:, 0] - alpha * residual, prediction[:, 1]),
                    dim=1,
                )
                proposal = reverse(corrected, offsets)
                direction = proposal - x
                trial = x + rho * direction

                trial_residual = forward_model(trial, offsets)[:, 0] - observed
                trial_objective = 0.5 * trial_residual.square().mean()
                threshold = objective + armijo_c * rho * (gradient * direction).sum()

                if trial_objective <= threshold:
                    x = trial
                    accepted += 1
                    rmse = trial_residual.square().mean().sqrt().item() * velocity_scale
                    if rmse <= target:
                        return x, accepted, rmse
                    break

                alpha *= 0.5
            else:
                return x, accepted, rmse

    return x, accepted, rmse


def solve_s128_dipg(initial, lags, observed, reverse):
    state = initial.detach()
    steps = 0
    while steps < 16:
        with torch.enable_grad():
            x = state.detach().requires_grad_(True)
            predicted = s128_forward(x, lags)
            residual = predicted[:, 0] - observed
            loss = 0.5 * residual.square().mean()
            if (
                2 * loss.detach()
            ).sqrt().item() * saffman128_scale <= s128_shared_target:
                break
            (gradient,) = torch.autograd.grad(loss, x)

        with torch.no_grad():
            predicted = predicted.detach()
            residual = residual.detach()
            for reduction in range(9):
                alpha = 1.6 * 0.5**reduction
                corrected = torch.stack(
                    (predicted[:, 0] - alpha * residual, predicted[:, 1]), dim=1
                )
                proposal = reverse(corrected, lags)
                displacement = 0.4 * (proposal - state)
                directional = (gradient * displacement).sum()
                if directional.item() >= 0:
                    continue

                candidate = state + displacement
                candidate_residual = s128_forward(candidate, lags)[:, 0] - observed
                candidate_loss = 0.5 * candidate_residual.square().mean()
                if candidate_loss.item() <= (loss.detach() + 1e-4 * directional).item():
                    state = candidate
                    steps += 1
                    break
            else:
                break

    return state, steps


def solve_s128_lm(initial, lags, observed, damping):
    def predict_t1(state):
        return s128_forward(state, lags)[:, 0]

    state = initial.detach()
    accepted_steps = 0
    total_cg_steps = 0

    for _ in range(16):
        prediction, pullback = vjp(predict_t1, state)
        residual = prediction - observed
        if (
            residual.square().mean().sqrt().item() * saffman128_scale
            <= s128_shared_target
        ):
            break

        # Solve (JᵀJ + damping * I) direction = -Jᵀ residual.
        gradient = pullback(residual)[0]
        direction = torch.zeros_like(state)
        cg_residual = -gradient
        search = cg_residual
        squared = cg_residual.square().sum()
        tolerance = squared * 1e-6  # Relative CG residual tolerance of 1e-3.

        for _ in range(30):
            if squared.item() <= tolerance.item():
                break
            _, tangent = jvp(predict_t1, (state,), (search,))
            product = pullback(tangent)[0] + damping * search
            curvature = (search * product).sum()
            if curvature.item() <= 0:
                break

            step = squared / curvature
            direction = direction + step * search
            cg_residual = cg_residual - step * product
            next_squared = cg_residual.square().sum()
            search = cg_residual + (next_squared / squared) * search
            squared = next_squared
            total_cg_steps += 1

        slope = (gradient * direction).sum().item()
        if slope >= 0:
            break

        objective = 0.5 * residual.square().sum().item()
        for reduction in range(9):
            step = 0.5**reduction
            candidate = state + step * direction
            candidate_objective = (
                0.5 * (predict_t1(candidate) - observed).square().sum().item()
            )
            if candidate_objective <= objective + 1e-4 * step * slope:
                state = candidate
                accepted_steps += 1
                break
        else:
            break

    return state, accepted_steps, total_cg_steps


def bind(forward, resolution, scale, settings):
    """Bind extracted functions to their recorded checkpoint configuration."""
    from types import FunctionType

    namespace = dict(
        globals(),
        forward_model=forward,
        s128_forward=forward,
        velocity_scale=scale,
        saffman128_scale=scale,
        s128_shared_target=settings["measurement_rmse_target"],
        max_iterations=settings["max_outer_steps"],
        max_backtracks=settings["max_backtracks"],
        alpha0=settings["dipg_alpha0"],
        rho=settings["dipg_relaxation"],
        armijo_c=settings["armijo_c"],
    )
    # CG defaults in the extracted function are the archived 30 / 1e-3 settings.
    if (
        settings.get("lm_max_cg_steps", 30) != 30
        or settings.get("lm_cg_relative_tolerance", 1e-3) != 1e-3
    ):
        raise ValueError("Protocol CG settings differ from extracted implementation")
    if resolution == 128 and (
        settings["max_outer_steps"] != 16
        or settings["max_backtracks"] != 8
        or settings["dipg_alpha0"] != 1.6
        or settings["dipg_relaxation"] != 0.4
        or settings["armijo_c"] != 1e-4
    ):
        raise ValueError("128-cubed solver settings differ from frozen source")
    names = (
        ["solve_s128_dipg", "solve_s128_lm"]
        if resolution == 128
        else ["solve_dipg_to_target", "solve_full_t1_lm_to_target"]
    )
    functions = []
    for name in names:
        original = globals()[name]
        raw = getattr(original, "__wrapped__", original)
        fn = FunctionType(
            raw.__code__, namespace, name, raw.__defaults__, raw.__closure__
        )
        functions.append(
            torch.no_grad()(fn) if hasattr(original, "__wrapped__") else fn
        )
    return tuple(functions)
