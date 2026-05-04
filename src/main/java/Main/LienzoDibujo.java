
package Main;

/**
 *
 * @author Manfred Armijos
 */
import javax.swing.*;
import java.awt.*;
import java.awt.event.*;
import java.util.Stack;

/**
 * Panel de Swing que captura trazos del ratón y los convierte en una
 * matriz de píxeles 28×28 para su reconocimiento por la red neuronal.
 *
 * Estructuras de datos empleadas:
 * • int[][] — representación del lienzo 28×28
 * • Stack<int[][]> — historial de estados para deshacer trazos (LIFO)
 */
public class LienzoDibujo extends JPanel {

    private static final int TAMANIO = 28; // píxeles internos
    private static final int ESCALA = 10; // factor de visualización → 280×280
    private static final int GROSOR_PINCEL = 1; // radio del pincel en unidades de píxel

    /** Matriz 28×28 que guarda la intensidad de cada píxel (0-255). */
    private int[][] pixeles = new int[TAMANIO][TAMANIO];

    /**
     * Pila de estados anteriores del lienzo — permite deshacer trazos.
     * Cada push guarda una copia profunda de la matriz actual.
     */
    private final Stack<int[][]> pilaDeshacer = new Stack<>();

    // ── Constructor ───────────────────────────────────────────────────────────

    public LienzoDibujo() {
        setPreferredSize(new Dimension(TAMANIO * ESCALA, TAMANIO * ESCALA));
        setBackground(Color.BLACK);
        setCursor(Cursor.getPredefinedCursor(Cursor.CROSSHAIR_CURSOR));

        MouseAdapter ma = new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent e) {
                guardarEstado(); // push antes de empezar trazo
                pintar(e.getX(), e.getY());
            }

            @Override
            public void mouseDragged(MouseEvent e) {
                pintar(e.getX(), e.getY());
            }
        };

        addMouseListener(ma);
        addMouseMotionListener(ma);
    }

    // ── Pintura de píxeles ────────────────────────────────────────────────────

    /**
     * Pinta un área gaussiana alrededor del punto del ratón.
     * Sigma reducido (1.2) para trazo más fino, parecido a MNIST.
     */
    private void pintar(int mouseX, int mouseY) {
        int px = mouseX / ESCALA;
        int py = mouseY / ESCALA;

        for (int dy = -GROSOR_PINCEL; dy <= GROSOR_PINCEL; dy++) {
            for (int dx = -GROSOR_PINCEL; dx <= GROSOR_PINCEL; dx++) {
                int nx = px + dx, ny = py + dy;
                if (nx >= 0 && nx < TAMANIO && ny >= 0 && ny < TAMANIO) {
                    double dist2 = dx * dx + dy * dy;
                    // sigma=0.8 → caída rápida, centro brillante, bordes tenues
                    int incremento = (int) (255 * Math.exp(-dist2 / (2 * 0.8 * 0.8)));
                    pixeles[ny][nx] = Math.min(255, pixeles[ny][nx] + incremento);
                }
            }
        }
        repaint();
    }

    // ── Pila de deshacer ──────────────────────────────────────────────────────

    /**
     * Guarda una copia profunda del estado actual del lienzo.
     * Llamado antes de cada trazo nuevo.
     */
    public void guardarEstado() {
        int[][] copia = new int[TAMANIO][TAMANIO];
        for (int i = 0; i < TAMANIO; i++)
            copia[i] = pixeles[i].clone();
        pilaDeshacer.push(copia);
    }

    /**
     * Restaura el estado anterior (pop de la pila).
     * Si la pila está vacía, limpia el lienzo completamente.
     */
    public void deshacer() {
        if (!pilaDeshacer.isEmpty()) {
            pixeles = pilaDeshacer.pop();
        } else {
            limpiar();
        }
        repaint();
    }

    /** Limpia el lienzo y vacía la pila de deshacer. */
    public void limpiar() {
        pixeles = new int[TAMANIO][TAMANIO];
        pilaDeshacer.clear();
        repaint();
    }

    // ── Conversión a Matrix ───────────────────────────────────────────────────

    /**
     * Aplana la matriz 28×28 a una Matrix 1×784 normalizada a [0, 1].
     *
     * Antes de aplanar, centra el contenido dibujado respecto al bounding-box
     * para que coincida con el formato de MNIST (dígito centrado en 28×28).
     * Esto mejora drásticamente el reconocimiento de dígitos como 1 y 7.
     *
     * @return Matrix 1×784 lista para ser clasificada por la red neuronal
     */
    public Matrix obtenerMatriz() {
        // 1. Calcular bounding-box del contenido dibujado
        int minX = TAMANIO, maxX = -1, minY = TAMANIO, maxY = -1;
        for (int i = 0; i < TAMANIO; i++) {
            for (int j = 0; j < TAMANIO; j++) {
                if (pixeles[i][j] > 15) {
                    if (j < minX) minX = j;
                    if (j > maxX) maxX = j;
                    if (i < minY) minY = i;
                    if (i > maxY) maxY = i;
                }
            }
        }

        // Si el lienzo está vacío, devolver ceros
        if (maxX < 0) return Matrix.fromArray(new double[784]);

        // 2. Calcular el desplazamiento para centrar
        int cxActual = (minX + maxX) / 2;
        int cyActual = (minY + maxY) / 2;
        int offsetX  = (TAMANIO / 2) - cxActual;
        int offsetY  = (TAMANIO / 2) - cyActual;

        // 3. Copiar con desplazamiento al nuevo arreglo
        double[] datos = new double[TAMANIO * TAMANIO];
        for (int i = 0; i < TAMANIO; i++) {
            for (int j = 0; j < TAMANIO; j++) {
                int srcI = i - offsetY;
                int srcJ = j - offsetX;
                if (srcI >= 0 && srcI < TAMANIO && srcJ >= 0 && srcJ < TAMANIO)
                    datos[i * TAMANIO + j] = pixeles[srcI][srcJ] / 255.0;
            }
        }
        return Matrix.fromArray(datos);
    }

    // ── Consulta de estado ────────────────────────────────────────────────────

    public boolean estaVacio() {
        for (int[] fila : pixeles)
            for (int v : fila)
                if (v > 0)
                    return false;
        return true;
    }

    // ── Renderizado ───────────────────────────────────────────────────────────

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        Graphics2D g2 = (Graphics2D) g;
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        for (int i = 0; i < TAMANIO; i++) {
            for (int j = 0; j < TAMANIO; j++) {
                int val = pixeles[i][j];
                if (val > 0) {
                    // Degradado suave de negro → blanco
                    g2.setColor(new Color(val, val, val));
                    g2.fillRect(j * ESCALA, i * ESCALA, ESCALA, ESCALA);
                }
            }
        }

        // Cuadrícula sutil para orientación
        g2.setColor(new Color(40, 40, 40));
        for (int k = 0; k <= TAMANIO; k++) {
            g2.drawLine(k * ESCALA, 0, k * ESCALA, TAMANIO * ESCALA);
            g2.drawLine(0, k * ESCALA, TAMANIO * ESCALA, k * ESCALA);
        }
    }
}

