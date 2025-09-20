from __future__ import annotations
import numpy as np
from typing import List

# ----------------------------
# Configuração do modelo
# ----------------------------
states: List[str] = ["Ensolarado", "Nublado", "Chuvoso"]
state_to_idx = {s: i for i, s in enumerate(states)}

# Matriz de transição (linhas somam ~1.0)
transition_matrix = np.array([
    [0.80, 0.15, 0.05],  # de Ensolarado -> (Ensolarado, Nublado, Chuvoso)
    [0.20, 0.60, 0.20],  # de Nublado    -> (...)
    [0.25, 0.25, 0.50],  # de Chuvoso    -> (...)
], dtype=float)

initial_state = "Ensolarado"
num_days = 10
rng = np.random.default_rng(42)  # defina uma seed para reprodutibilidade

# ----------------------------
# Utilitários
# ----------------------------
def validate_transition_matrix(P: np.ndarray) -> None:
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("A matriz de transição deve ser quadrada.")
    if not np.all(P >= 0):
        raise ValueError("A matriz de transição não pode ter probabilidades negativas.")
    row_sums = P.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        raise ValueError("Cada linha da matriz de transição deve somar 1.0.")

def get_state_index(state: str) -> int:
    if state not in state_to_idx:
        raise ValueError(f"Estado '{state}' não está na lista de estados: {states}")
    return state_to_idx[state]

# ----------------------------
# 1) Simulação estocástica (amostragem)
# ----------------------------
def predict_weather_simulated(initial_state: str, num_days: int) -> List[str]:
    validate_transition_matrix(transition_matrix)
    current_idx = get_state_index(initial_state)
    forecast_idx = [current_idx]

    for _ in range(num_days - 1):
        probs = transition_matrix[current_idx]
        # escolha do próximo estado segundo a distribuição da linha atual
        next_idx = rng.choice(len(states), p=probs)
        forecast_idx.append(next_idx)
        current_idx = next_idx

    return [states[i] for i in forecast_idx]

# ----------------------------
# 2) Previsão determinística da distribuição (potência de matriz)
#    Retorna a distribuição de probabilidade sobre os estados no dia k.
# ----------------------------
def distribution_after_k_days(initial_state: str, k: int) -> np.ndarray:
    validate_transition_matrix(transition_matrix)
    init_vec = np.zeros(len(states), dtype=float)
    init_vec[get_state_index(initial_state)] = 1.0  # one-hot do estado inicial
    # Distribuição após k passos: pi_k = pi_0 @ P^k
    Pk = np.linalg.matrix_power(transition_matrix, k)
    return init_vec @ Pk  # shape: (n_estados,)

# ----------------------------
# Exemplo de uso
# ----------------------------
if __name__ == "__main__":
    # Simulação (sequência de estados)
    forecast = predict_weather_simulated(initial_state, num_days)
    print(f"Estado inicial: {initial_state}")
    print("Previsão (simulada) para os próximos dias:")
    for day, st in enumerate(forecast, start=1):
        print(f"Dia {day}: {st}")

    # Distribuição de probabilidade exata no dia D (sem sorteio)
    D = 5
    dist_D = distribution_after_k_days(initial_state, D-1)  # dia D considerando inicial como dia 1
    print(f"\nDistribuição de probabilidades no Dia {D}:")
    for s, p in zip(states, dist_D):
        print(f"P({s}) = {p:.4f}")
