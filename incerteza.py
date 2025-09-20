from scipy.stats import norm
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# 1) Estrutura da rede (grafo dirigido)
model = DiscreteBayesianNetwork([
    ('HistoricoCompras', 'Compra'),
    ('TempoNoSite', 'Compra'),
    ('ClicouEmPromocao', 'Compra')
])

# 2) CPDs (tabelas de probabilidade)
# Estados assumidos: 0/1 (interprete como Não/Sim ou Baixo/Alto)
cpd_historico = TabularCPD(variable='HistoricoCompras', variable_card=2, values=[[0.7], [0.3]])
cpd_tempo     = TabularCPD(variable='TempoNoSite',      variable_card=2, values=[[0.6], [0.4]])
cpd_promocao  = TabularCPD(variable='ClicouEmPromocao', variable_card=2, values=[[0.8], [0.2]])

# Para a variável 'Compra', a ordem das colunas segue o produto cartesiano
# dos pais na mesma ordem listada em 'evidence': HistoricoCompras, TempoNoSite, ClicouEmPromocao
# e, dentro de cada pai, a ordem dos estados é 0 depois 1.
cpd_compra = TabularCPD(
    variable='Compra',
    variable_card=2,
    values=[
        [0.9, 0.7, 0.8, 0.4, 0.6, 0.2, 0.3, 0.1],  # P(Compra=0 | pais)
        [0.1, 0.3, 0.2, 0.6, 0.4, 0.8, 0.7, 0.9]   # P(Compra=1 | pais)
    ],
    evidence=['HistoricoCompras', 'TempoNoSite', 'ClicouEmPromocao'],
    evidence_card=[2, 2, 2]
)

# 3) Adiciona CPDs ao modelo e valida
model.add_cpds(cpd_historico, cpd_tempo, cpd_promocao, cpd_compra)
assert model.check_model(), "Modelo inconsistente: verifique as CPDs."

# 4) Inferência
infer = VariableElimination(model)
query_res = infer.query(
    variables=['Compra'],
    evidence={'HistoricoCompras': 1, 'TempoNoSite': 0, 'ClicouEmPromocao': 1}
)

# query_res é um DiscreteFactor; para imprimir bonito:
# Estados: 0 = "não compra", 1 = "compra"
probs = query_res.values  # array com as probabilidades em ordem dos estados
print("Probabilidades de Compra dado as evidências:")
print(f"P(Compra=0 | evid) = {probs[0]:.4f}")
print(f"P(Compra=1 | evid) = {probs[1]:.4f}")

# 5) Exemplo de incerteza contínua fora da rede: tempo ~ Normal(media, sigma)
media_tempo = 5   # minutos
desvio_padrao_tempo = 2
tempo_observado = 6
prob_tempo = norm.cdf(tempo_observado, loc=media_tempo, scale=desvio_padrao_tempo)
print(f"P(TempoNoSite ≤ {tempo_observado} min) = {prob_tempo:.2f}")


