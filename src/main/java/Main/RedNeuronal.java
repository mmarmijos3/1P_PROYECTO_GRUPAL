
package Main;

/**
 *
 * @author Manfred Armijos
 */
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Red neuronal feedforward.
 * Arquitectura: 784 → 25 (sigmoide) → 10 (softmax).
 * Entrenamiento: SGD con backpropagation.
 */
public class RedNeuronal {

    /** Lista dinámica de capas — permite profundidad flexible. */
    private final List<Capa> capas;

    // ── Constructor ───────────────────────────────────────────────────────────

    /**
     * @param entradas     número de características de entrada (784 para MNIST)
     * @param neuronasXCapa arreglo con la cantidad de neuronas de cada capa;
     *                     la última es la de salida.
     */
    public RedNeuronal(int entradas, int[] neuronasXCapa) {
        capas = new ArrayList<>();
        Random rng = new Random(42);
        int prev = entradas;
        for (int i = 0; i < neuronasXCapa.length; i++) {
            boolean esSalida = (i == neuronasXCapa.length - 1);
            capas.add(Capa.crear(prev, neuronasXCapa[i], rng, esSalida));
            prev = neuronasXCapa[i];
        }
    }

    // ── Forward propagation ───────────────────────────────────────────────────

    /** Propaga X por todas las capas y retorna los logits de salida. */
    public Matrix forward(Matrix X) {
        Matrix out = X;
        for (Capa c : capas)
            out = c.forward(out);
        return out; // logits 1×10
    }

    // ── Softmax ───────────────────────────────────────────────────────────────

    /**
     * Softmax con estabilización numérica (resta el máximo).
     * Entrada: logits 1×10. Salida: probabilidades 1×10.
     */
    public Matrix softmax(Matrix logits) {
        // Encontrar máximo para estabilidad numérica
        double max = Double.NEGATIVE_INFINITY;
        for (int j = 0; j < logits.cols; j++)
            if (logits.get(0, j) > max) max = logits.get(0, j);

        Matrix result = new Matrix(1, logits.cols);
        double sum = 0.0;
        for (int j = 0; j < logits.cols; j++) {
            double e = Math.exp(logits.get(0, j) - max);
            result.set(0, j, e);
            sum += e;
        }
        for (int j = 0; j < result.cols; j++)
            result.set(0, j, result.get(0, j) / sum);
        return result;
    }

    // ── Predicción ────────────────────────────────────────────────────────────

    /**
     * Ejecuta forward, aplica softmax y retorna el índice de la clase predicha.
     *
     * @param X entrada 1×784
     * @return dígito predicho (0-9)
     */
    public int predecir(Matrix X) {
        Matrix logits = forward(X);
        Matrix probs  = softmax(logits);
        int best = 0;
        for (int j = 1; j < probs.cols; j++)
            if (probs.get(0, j) > probs.get(0, best)) best = j;
        return best;
    }

    /**
     * Igual que predecir, pero también retorna el vector de probabilidades.
     */
    public PredResult predecirConProbs(Matrix X) {
        Matrix logits = forward(X);
        Matrix probs  = softmax(logits);
        int best = 0;
        for (int j = 1; j < probs.cols; j++)
            if (probs.get(0, j) > probs.get(0, best)) best = j;
        return new PredResult(best, probs);
    }

    /** Contenedor simple para resultado de predicción + probabilidades. */
    public static class PredResult {
        public final int clase;
        public final Matrix probabilidades;
        PredResult(int clase, Matrix probs) {
            this.clase = clase;
            this.probabilidades = probs;
        }
    }

    // ── Backpropagation ───────────────────────────────────────────────────────

    /**
     * Entrena con una sola muestra (SGD estocástico).
     *
     * @param X  entrada 1×784
     * @param Y  etiqueta one-hot 1×10
     * @param lr tasa de aprendizaje
     * @return pérdida de entropía cruzada de esta muestra
     */
    public double backprop(Matrix X, Matrix Y, double lr) {
        // 1. Forward completo
        Matrix logits = forward(X);
        Matrix probs  = softmax(logits);

        // Pérdida de entropía cruzada: L = -log(p_clase_real)
        double loss = 0.0;
        for (int j = 0; j < Y.cols; j++)
            if (Y.get(0, j) > 0.5)
                loss = -Math.log(Math.max(probs.get(0, j), 1e-15));

        // 2. Gradiente en la capa de salida: dZ_salida = softmax - Y
        Matrix dZ = probs.subtract(Y); // 1×10

        // 3. Retropropagación capa a capa (de salida hacia entrada)
        for (int i = capas.size() - 1; i >= 0; i--) {
            Capa capa = capas.get(i);

            // dW = A_prev^T · dZ
            Matrix dW = capa.A_prev.transpose().multiply(dZ);
            // db = sum(dZ) (solo 1 muestra, ya es 1 fila)
            Matrix db = dZ.sumRows();

            // Propagación hacia la capa anterior (si existe)
            Matrix dZ_prev = null;
            if (i > 0) {
                Capa capaAnterior = capas.get(i - 1);
                // dA_prev = dZ · W^T
                Matrix dA_prev = dZ.multiply(capa.W.transpose());
                // dZ_prev = dA_prev ⊙ sigmoid'(Z_anterior)
                // sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z)) = A * (1 - A)
                Matrix sigmoidDeriv = capaAnterior.A.apply(a -> a * (1.0 - a));
                dZ_prev = dA_prev.elementWiseMultiply(sigmoidDeriv);
            }

            // Actualizar parámetros: W -= lr * dW,  b -= lr * db
            capa.W = capa.W.subtract(dW.scale(lr));
            capa.b = capa.b.subtract(db.scale(lr));

            dZ = dZ_prev; // propagar gradiente hacia arriba
        }

        return loss;
    }

    // ── Entrenamiento ─────────────────────────────────────────────────────────

    /**
     * Itera sobre el dataset durante el número de épocas indicado.
     *
     * @param Xs     lista de entradas (cada una 1×784)
     * @param Ys     lista de etiquetas one-hot (cada una 1×10)
     * @param epocas número de pasadas completas por el dataset
     * @param lr     tasa de aprendizaje
     */
    public void entrenar(List<Matrix> Xs, List<Matrix> Ys, int epocas, double lr) {
        int n = Xs.size();
        System.out.println("Iniciando entrenamiento: " + n + " muestras, " +
                           epocas + " épocas, lr=" + lr);
        for (int epoca = 1; epoca <= epocas; epoca++) {
            double lossTotal = 0.0;
            for (int k = 0; k < n; k++)
                lossTotal += backprop(Xs.get(k), Ys.get(k), lr);
            if (epoca % 20 == 0 || epoca == 1)
                System.out.printf("  Época %3d/%d  — pérdida promedio: %.4f%n",
                                  epoca, epocas, lossTotal / n);
        }
        System.out.println("Entrenamiento completado.");
    }

    // ── Evaluación ────────────────────────────────────────────────────────────

    /**
     * Calcula la precisión sobre un conjunto de prueba.
     *
     * @return precisión en [0, 1]
     */
    public double evaluar(List<Matrix> Xs, List<Matrix> Ys) {
        int correctos = 0;
        for (int k = 0; k < Xs.size(); k++) {
            int pred = predecir(Xs.get(k));
            // Obtener etiqueta real: índice del 1 en el vector one-hot
            int real = 0;
            for (int j = 0; j < Ys.get(k).cols; j++)
                if (Ys.get(k).get(0, j) > 0.5) { real = j; break; }
            if (pred == real) correctos++;
        }
        return (double) correctos / Xs.size();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("RedNeuronal:\n");
        for (Capa c : capas) sb.append("  ").append(c).append("\n");
        return sb.toString();
    }
}

