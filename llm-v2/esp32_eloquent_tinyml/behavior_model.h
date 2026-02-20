#pragma once

// =================================================================================================
// ATENCAO: ESTE ARQUIVO EH UM PLACEHOLDER!
// Voce precisa gerar o conteudo real deste arquivo usando a ferramenta de linha de comando da
// biblioteca eloquent_tinyml. Depois de instalar a biblioteca (pip install eloquent_tinyml),
// rode o seguinte comando no terminal, a partir da pasta raiz do projeto (Projeto-Jair):
//
// eloquent_tinyml --export llm-v2/outputs/behavior_model_quantized.tflite --output llm-v2/esp32_eloquent_tinyml/behavior_model.h --name behaviorModel
// =================================================================================================


#ifdef __has_attribute
#define HAVE_ATTRIBUTE(x) __has_attribute(x)
#else
#define HAVE_ATTRIBUTE(x) 0
#endif
#if HAVE_ATTRIBUTE(aligned) || (defined(__GNUC__) && !defined(__clang__))
#define DATA_ALIGN_ATTRIBUTE __attribute__((aligned(4)))
#else
#define DATA_ALIGN_ATTRIBUTE
#endif

// As definicoes abaixo sao placeholders e serao substituidas pelo conteudo gerado
#define TF_NUM_INPUTS 50
#define TF_NUM_OUTPUTS 3
#define TF_NUM_OPS 5 // Valor estimado. O valor real sera gerado pela ferramenta.

/**
 * Funcao placeholder. A versao real com os operadores corretos sera gerada pela ferramenta.
 */
template<class TF>
void registerNetworkOps(TF& nn) {
    // Exemplo: nn.resolver.AddFullyConnected();
    // O conteudo real desta funcao sera preenchido automaticamente.
}

// Array de modelo placeholder. O conteudo real sera gerado automaticamente.
const unsigned char behaviorModel[] DATA_ALIGN_ATTRIBUTE = { 0x00 };
