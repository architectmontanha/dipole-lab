# Dipole Lab

Laboratório interativo de eletrodinâmica: uma matriz de emissores sincronizados (dipolos de Hertz) onde você controla apenas as **relações** entre eles — fase, distância, geometria — e mede o que o coletivo produz. Interferência, energia, potência radiada, e a tradução honesta disso em números de relatividade geral.

*Interactive electrodynamics lab: a Hertzian dipole array where you control only the relations between emitters and measure what the collective produces. Portuguese-first; the physics core is language-agnostic.*

![status](https://img.shields.io/badge/física-validada_vs_Larmor-4fd8eb) ![license](https://img.shields.io/badge/license-MIT-green)

---

## O que ele revela

**1. O efeito coletivo existe, é mensurável, e mora inteiramente nas relações.**
Os emissores são todos idênticos. Mesmo assim, o mapa mostra regiões onde o conjunto concentra até N vezes mais energia do que a soma dos emissores isolados, e regiões onde emissores reais, gastando energia real, produzem quase nada. Tudo que varia entre esses pontos é o tecido de fases relativas. Os campos somam linearmente (Maxwell garante); a energia, que é quadrática, não soma. Os termos cruzados são o efeito coletivo, e o lab os pinta na tela.

**2. Leis efetivas têm domínio de validade, e a fronteira pode ser medida em vez de postulada.**
Existe um regime (espaçamento pequeno diante do comprimento de onda) em que uma única variável coletiva, o parâmetro de ordem `r` de Kuramoto, prevê a potência total radiada: `P = N²r²P₁`. O lab varre 49 configurações de fase e mostra os pontos caindo na reta com desvio médio de 0,026. Aumente o espaçamento para 1,5λ e a mesma varredura se espalha com desvio de 0,37. Nada da física quebrou entre os dois casos. O que quebrou foi a suficiência do resumo, e o desvio medido é a definição operacional da fronteira. A propósito: o regime onde o resumo falha é exatamente o que a engenharia de antenas explora para apontar feixes.

**3. Empuxo é fluxo de momento, e o lab mede a conta fechando.**
Arranjo coerente concentra energia — e isso não empurra nada. A força líquida sobre tudo dentro de uma superfície é `∮⟨T⟩·n̂ dA`, o momento que atravessa a superfície, e mais nada; em regime periódico não há terceiro termo onde esconder empuxo. O lab integra isso e mostra na tela em unidades de `P/c`, o teto do foguete de fóton: fase uniforme dá **0,000000**, fase progressiva dá **0,47** e **0,67** conforme o feixe é apontado. A mesma medida derruba a intuição de que coerência gera empuxo — a configuração de coerência máxima (`r`=1) tem força zero, e a de coerência nula (`r`=0) tem a maior de todas. Dois anéis com a fase circulando em sentidos opostos dão zero em todo espaçamento, por regra de seleção azimutal e não por cancelamento; inverta um dos sentidos e o empuxo aparece, como recuo de feixe comum.

**4. Quantos degraus separam energia organizada de gravidade detectável.**
Energia concentrada pesa e curva o espaço-tempo; isso é física estabelecida, e o lab calcula o tensor energia-momento completo em qualquer ponto (clique no mapa). O resultado numérico é que a perturbação métrica de um arranjo de laboratório fica cerca de 31 ordens de grandeza abaixo da sensibilidade do LIGO, e a emissão de ondas gravitacionais do arranjo pulsante fica na casa de 10⁻⁹⁷ W. O lab não vende promessa nem enterra a pergunta: ele entrega a régua, configuração por configuração.

## Para quem serve

- **Curiosos e estudantes** que querem *ver* interferência, coerência e arranjo de fases funcionando, em vez de aceitar fórmulas.
- **Professores** que precisam de um demonstrador vivo de superposição, phased arrays e limites de validade de aproximações.
- **Quem pensa em sistemas** e quer um caso concreto onde relações têm prioridade operacional sobre objetos: mesmos componentes, comportamentos radicalmente diferentes, e toda a diferença explicada pelas relações.
- **Quem tem uma hipótese própria** sobre efeitos coletivos e quer o exemplo de como transformá-la em experimento numérico com validação e barra de erro, antes de gastar um centavo em bancada física.

## Como usar

Requisitos: Python 3 com NumPy (`pip install numpy`).

```
python server.py
```

Abra http://localhost:8744 (no Windows, o `INICIAR-DIPOLE-LAB.bat` faz os dois passos).

### Controles

| Controle | O que governa |
|---|---|
| N dipolos | Quantos emissores existem |
| Geometria | O desenho do arranjo: linha, anel ou grade |
| Espaçamento | Distância entre vizinhos, em comprimentos de onda — é o parâmetro de regime do sistema |
| Frequência | A nota comum a todos |
| Fase | A relação pura: uníssono, oposição alternada, ou onda de atraso progressiva |
| Respiração | O arranjo inteiro pulsando (aproximação quase-estática), com amplitude e fase do ciclo |

### O que cada tela mostra

- **Mapa da esquerda:** densidade de energia (escala log) com o fluxo de energia em setas. Passe o mouse para valores; **clique** para o tensor energia-momento 4×4 completo naquele ponto.
- **Mapa da direita:** a razão entre o coletivo e a soma dos individuais. Cinza = soma simples, laranja = reforço (teto: N), azul = cancelamento. É o efeito coletivo isolado numa imagem.
- **Esfera de fases:** cada emissor é um ponto; a seta é o estado coletivo (parâmetro de ordem).
- **Gráfico de varredura:** o teste da lei `P = N²r²P₁` contra 49 configurações de fase, com o desvio médio na tela.

### Três roteiros de experimento

1. **O coro e o cancelamento.** N=8, anel, fase uniforme. Olhe o mapa da razão. Troque para fase alternada e veja o azul dominar: os mesmos emissores, quase nenhuma energia líquida. A diferença inteira é relacional.
2. **O feixe (o princípio do radar e do 5G).** Linha, espaçamento 0,5λ, fase progressiva. Gire o Δφ e veja o lóbulo de energia varrer o espaço sem que nenhum emissor se mova. Você está apontando energia com pura coreografia de fases.
3. **A fronteira da lei.** Espaçamento 0,05λ, botão "varrer fases": pontos na reta, desvio ~0,03. Espaçamento 1,5λ, varra de novo: desvio ~0,37. Você acabou de medir o domínio de validade de uma lei efetiva.

## Validação

```
python physics.py
```

Confere o núcleo contra resultados exatos conhecidos: potência de um dipolo contra a fórmula de Larmor (erro 0,0000%) e os três limites clássicos de dois dipolos (4×P₁ coerente colado, 2×P₁ distante, ~0 em anti-fase). Depois a força líquida: contra a integral analítica do padrão de radiação de um par endfire (mesmas seis casas), e contra si mesma em esferas de raio 20λ, 60λ e 180λ (idêntica — se fosse artefato de superfície, não seria). Se esses números não baterem na sua máquina, não confie no resto.

## Honestidade epistemológica

As equações resolvidas aqui são as de Maxwell, lineares e conhecidas. Este simulador não pode, por construção, revelar física fora delas, e desconfie de qualquer simulação que prometa o contrário. O que ele faz é quantificar com rigor os termos que a intuição costuma perder: os cruzamentos quadráticos da energia, o acoplamento de radiação entre pares, e a distância real entre um arranjo de bancada e qualquer efeito gravitacional mensurável. Aproximações declaradas: dipolos pontuais ideais com momento fixo, corte de campo próximo em λ/8 (o valor absoluto da energia integrada depende dele; as razões, não) e respiração quase-estática, válida para velocidades muito menores que c.

## Arquivos

| Arquivo | O que é |
|---|---|
| `physics.py` | Núcleo físico em NumPy puro, com auto-validação no `__main__` |
| `server.py` | Servidor local (porta 8744) com os endpoints `/api/simulate`, `/api/probe`, `/api/sweep` |
| `index.html` | Interface completa, sem dependências externas |

## Licença

MIT. Use, estude, modifique, redistribua.

*Montanha*
