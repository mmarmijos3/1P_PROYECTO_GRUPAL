
package Main;

/**
 *
 * @author Manfred Armijos
 */
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

/**
 * Funciones auxiliares para codificación one-hot y carga de datos MNIST.
 */
public class Util {

    /**
     * Mapa que traduce un dígito (0-9) a su vector one-hot.
     * Acceso O(1) gracias al HashMap.
     */
    public static final HashMap<Integer, double[]> ONE_HOT_MAP;

    static {
        ONE_HOT_MAP = new HashMap<>();
        for (int digito = 0; digito <= 9; digito++) {
            double[] vec = new double[10];
            vec[digito] = 1.0;
            ONE_HOT_MAP.put(digito, vec);
        }
    }

    // ── One-hot encoding ──────────────────────────────────────────────────────

    /**
     * Retorna una Matrix 1×10 con el vector one-hot del dígito indicado.
     * Recuperación O(1) desde el HashMap precalculado.
     */
    public static Matrix crearOneHot(int digito) {
        double[] vec = ONE_HOT_MAP.get(digito);
        return Matrix.fromArray(vec);
    }

    // ── Carga de datos MNIST ──────────────────────────────────────────────────

    /**
     * Lee un CSV de MNIST:
     *   Primera columna → etiqueta (0-9)
     *   Columnas 1-784  → valores de píxeles (0-255)
     *
     * Normaliza los píxeles a [0, 1].
     * Ignora líneas con encabezados (no numéricas).
     *
     * @param archivo ruta al archivo CSV
     * @param limite  número máximo de muestras a cargar
     * @return lista de pares [X (1×784), Y (1×10)]
     * @throws IOException si el archivo no existe o no puede leerse
     */
    public static List<Matrix[]> cargarMNIST(String archivo, int limite) throws IOException {
        List<Matrix[]> dataset = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(archivo))) {
            String linea;
            int conteo = 0;
            while ((linea = br.readLine()) != null && conteo < limite) {
                linea = linea.trim();
                if (linea.isEmpty()) continue;

                String[] partes = linea.split(",");
                if (partes.length < 785) continue;

                // Ignorar filas con encabezados (primera celda no numérica)
                int etiqueta;
                try {
                    etiqueta = Integer.parseInt(partes[0].trim());
                } catch (NumberFormatException e) {
                    continue; // cabecera u otra línea no numérica
                }

                // Leer los 784 píxeles y normalizar a [0, 1]
                double[] pixeles = new double[784];
                for (int i = 0; i < 784; i++) {
                    pixeles[i] = Integer.parseInt(partes[i + 1].trim()) / 255.0;
                }

                Matrix X = Matrix.fromArray(pixeles);
                Matrix Y = crearOneHot(etiqueta);
                dataset.add(new Matrix[]{X, Y});
                conteo++;
            }
        }
        return dataset;
    }

    // ── Separación de dataset ─────────────────────────────────────────────────

    /** Extrae la lista de entradas X de un dataset. */
    public static List<Matrix> extraerX(List<Matrix[]> dataset) {
        List<Matrix> xs = new ArrayList<>(dataset.size());
        for (Matrix[] par : dataset) xs.add(par[0]);
        return xs;
    }

    /** Extrae la lista de etiquetas Y de un dataset. */
    public static List<Matrix> extraerY(List<Matrix[]> dataset) {
        List<Matrix> ys = new ArrayList<>(dataset.size());
        for (Matrix[] par : dataset) ys.add(par[1]);
        return ys;
    }
}

