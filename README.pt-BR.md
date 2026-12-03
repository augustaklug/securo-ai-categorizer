# Categorizador por IA para o Securo

[English](README.md)

Plugin do [Securo](https://github.com/securo-finance/securo) que sugere a categoria das transações sem categoria, com um modelo de linguagem escolhido por você e a sua própria chave de API.

Não altera o núcleo do Securo. Roda no `plugins-runner`, só com a biblioteca padrão do Python, e fala com o Securo apenas pela API pública, com um token limitado a `transactions:write` e `categories:read`.

## Como funciona

A cada hora, ou uma vez por dia no horário que você escolher (e sempre que você aperta **Rodar agora** na conexão), a rotina:

1. Lê as transações sem categoria que a IA ainda não viu, as suas categorias e exemplos de como você já categorizou transações recentes.
2. Envia as transações ao modelo em grupos pequenos.
3. Grava cada resposta na própria transação:
   - **Categoria encontrada:** aplica a categoria, sinaliza a transação com a nota `[ai 92%] motivo` e acrescenta a tag `#ai`. A categoria é sempre a que melhor serve da sua lista; um número baixo (abaixo de 50%) avisa que é palpite.
   - **Nenhuma categoria serve:** não aplica nada e sinaliza com `[ai +] "Nome sugerido": motivo`. O plugin não cria categorias: crie-a, se concordar, e aplique.
   - **Abaixo da confiança mínima, se você definir uma:** deixa sem categoria e sinaliza com `[ai 60%?] "Categoria": motivo`.
   - **Sem resposta:** sinaliza com `[ai ?]` e acrescenta a tag.

Você revisa pela lista de **sinalizadas** do Securo: corrige a categoria que estiver errada e tira a sinalização. O filtro pela tag `#ai` mostra tudo o que a IA já tocou.

A tag é a memória do plugin. Uma transação com a tag nunca é enviada de novo. Para pedir outra sugestão, tire a tag (e a categoria) da transação.

Ficam de fora: transações divididas em várias categorias, pernas de transferência, ignoradas, despesas compartilhadas de outra pessoa e o principal de financiamento.

## Provedor e modelo

Cada provedor é uma **integração** do plugin. Ao adicionar a conexão, o Securo mostra a lista e você escolhe:

| Integração | Chave | Host |
|---|---|---|
| OpenRouter | openrouter.ai | `openrouter.ai` |
| OpenAI | platform.openai.com | `api.openai.com` |
| Anthropic (Claude) | Claude Console | `api.anthropic.com` |
| Google Gemini | Google AI Studio | `generativelanguage.googleapis.com` |

O **modelo** é um campo de texto obrigatório, sem valor padrão. Digite o id como o provedor escreve (por exemplo `openai/gpt-...` na OpenRouter). O plugin confere o nome na lista ao vivo do provedor:

- `?` lista os modelos que a sua chave pode usar, os mais novos primeiro. Na OpenRouter vêm com o preço por milhão de tokens (entrada/saída) e só os da OpenAI, Anthropic e Google que aceitam resposta estruturada.
- `?texto` procura em todos (`?mistral`, `?flash`).
- Um nome errado devolve os mais parecidos.

A lista aparece como erro da rotina, na própria conexão. Corrija o campo em **Editar** e a rotina roda de novo na hora.

**Segundo modelo** (opcional): recebe só o que o primeiro não decidiu com confiança, antes de gravar. Use um modelo mais forte do mesmo provedor.

### Por que assim

- **Lista fechada de provedores.** Um plugin só alcança os hosts declarados no manifesto, e quem instala vê e aceita cada um. Não dá para oferecer "qualquer URL compatível com a OpenAI", nem modelos locais (o proxy de saída recusa endereços privados). Para outros modelos (Mistral, DeepSeek, Llama), use a OpenRouter.
- **Uma integração por provedor**, e não um campo "provedor". O formulário de plugin só tem campos de texto e arquivo; a lista de integrações é a única lista de escolha de verdade que o Securo oferece.
- **Sem modelo padrão.** Nomes de modelo envelhecem em meses e cada chamada é paga por você. Um padrão embutido quebraria para todos quando o provedor aposentasse o modelo, e gastaria num modelo que você não escolheu.
- **Uma conexão basta.** Duas conexões funcionam (a segunda encontra a tag da primeira), mas não há motivo para ter mais de uma.

## Campos

| Campo | Obrigatório | O que é |
|---|---|---|
| Chave de API | sim (segredo) | A chave do provedor escolhido |
| Modelo | sim | Id do modelo, ou `?` para listar |
| Segundo modelo | não | Para o que o primeiro não decidir |
| Tag | não | Marca o que a IA já viu. Padrão `ai`. Só letras, dígitos, `-` e `_` |
| Confiança mínima | não | De 0 a 100. A categoria dada com menos que isso é citada na sinalização, sem ser aplicada. Vazio: sempre aplica |
| Máximo por dia | não | Transações enviadas por dia. Padrão 500 |
| Horário diário | não | `06:00`, ou `06:00 -03:00` com o fuso. Vazio: a cada hora |

### Horário diário

Sem o campo, a rotina roda a cada hora. Com ele, roda uma vez por dia: na primeira chamada do Securo depois do horário, ou seja, em até uma hora. O fuso vai junto, como `-03:00` (Brasília) ou um nome como `America/Sao_Paulo`; sem fuso, o horário é UTC. **Rodar agora** e salvar a conexão rodam na hora, em qualquer horário.

## Custo

O plugin não cobra nada; o provedor cobra cada pedido na sua conta. Para o gasto não fugir:

- Sem transação nova, nenhum pedido é feito.
- O limite diário vale para os dois modelos somados e recomeça às 00:00 UTC (21h em Brasília). "Executar agora" com o limite esgotado mostra um erro avisando; as execuções agendadas esperam em silêncio.
- Um pedido sem resposta legível é refeito uma vez só; depois a transação fica para você.
- Se uma rodada inteira falhar (chave, crédito, tempo), a rotina dá erro e o Securo espaça as próximas tentativas.
- O pedido pede esforço de raciocínio baixo (médio no segundo modelo), quando o modelo aceita.

Use um modelo pequeno e barato como primeiro. Cada pedido leva a lista de categorias, até 150 exemplos e de 15 a 25 transações.

## Privacidade

Vão para o provedor escolhido: descrição, data, valor, moeda e tipo de cada transação sem categoria, a categoria informada pelo banco, os nomes das suas categorias e grupos, e descrições de transações já categorizadas (os exemplos). Não vão: notas, nomes de contas, saldos, favorecidos nem nada das outras telas. A descrição de um Pix pode conter o nome de uma pessoa.

Os quatro hosts aparecem no consentimento da instalação, mas cada conexão só fala com o host do seu provedor.

## Tempo de execução

O `plugins-runner` encerra uma chamada depois de `PLUGINS_CALL_TIMEOUT` (60 segundos, se você não mudou). Com 60 segundos, a rotina envia cerca de 60 a 120 transações por rodada e continua na hora seguinte. Para esvaziar uma fila grande mais rápido, ou para usar um modelo lento, ponha `PLUGINS_CALL_TIMEOUT=600` no `.env` do Securo e recrie o `plugins-runner`.

## Instalar

Em **Configurações > Plugins**, procure "Categorizador por IA", instale e clique em **Adicionar conexão**. Só o dono do workspace instala plugins com código.

Para testar uma cópia local sem publicar, veja "Test your plugin locally" em [securo-finance/plugins](https://github.com/securo-finance/plugins).

## O que foi testado

- `python -m pytest`: provedores e Securo simulados.
- Com `SECURO_BACKEND=/caminho/securo/backend`: o manifesto passa no validador do Securo 0.24 e o plugin é carregado como o runner carrega (`python -I -S host.py`), e roda uma vez contra a API real do Securo com o token limitado aos escopos do manifesto.
- Em uso real: OpenRouter. OpenAI, Anthropic e Gemini seguem a documentação de cada um (dezembro de 2026) e ainda não foram usados com uma chave de verdade.

## Limites desta versão

- Sem tela própria de aceitar ou recusar: o Securo não deixa um plugin criar páginas. A revisão é pela lista de sinalizadas.
- Sem API de lotes (a metade do preço, com resposta em até 24 horas).
- As mensagens de erro são em inglês: o plugin não sabe o idioma de quem está olhando.

## Licença

AGPL-3.0-only, a mesma do Securo.
