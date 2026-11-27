package com.example.neuralnetwork.model;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.Layer;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Structure + propagation avant (Phase 1) sur architecture entierement
 * connectee. Cablage, connexions, poids [0,1], biais, entrees, somme ponderee
 * + biais + activation, coherence globale.
 *
 * <p><b>Phase 4 :</b> {@code predict} n'est autorise qu'en etat
 * {@code Trained}. Les tests de propagation mettent donc le reseau en
 * {@code Trained} via {@code train(...)} (hook no-op) avant d'appeler
 * {@code predict}. Les assertions de structure de la Phase 1 sont inchangees.
 */
class NeuralNetworkTest {

    /** Met un reseau en etat Trained (entrainement no-op) pour autoriser predict. */
    private static NeuralNetwork trained(NeuralNetwork net) {
        int in = net.inputLayer().size();
        int out = net.outputLayer().size();
        net.train(new double[][]{new double[in]}, new double[][]{new double[out]});
        return net;
    }

    // ---------- Structure : architecture entierement connectee ----------

    @Test
    void buildsExampleThreeFiveTwoFullyConnected() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(3, 5, 2);

        assertEquals(3, net.layers().size());
        assertInstanceOf(InputLayer.class, net.layers().get(0));
        assertInstanceOf(HiddenLayer.class, net.layers().get(1));
        assertInstanceOf(OutputLayer.class, net.layers().get(2));

        assertEquals(3, net.inputLayer().size());
        assertEquals(5, net.layers().get(1).size());
        assertEquals(2, net.outputLayer().size());

        long totalConnections = net.layers().stream()
                .flatMap(l -> l.neurons().stream())
                .mapToLong(n -> n.incomingConnections().size())
                .sum();
        assertEquals(25, totalConnections);

        for (Neuron n : net.inputLayer().neurons()) {
            assertTrue(n.incomingConnections().isEmpty());
        }
        for (Neuron n : net.layers().get(1).neurons()) {
            assertEquals(3, n.incomingConnections().size());
            assertEquals(2, n.outgoingConnections().size());
        }
        for (Neuron n : net.outputLayer().neurons()) {
            assertEquals(5, n.incomingConnections().size());
            assertTrue(n.outgoingConnections().isEmpty());
        }
    }

    @Test
    void everyConnectionHasWeightInUnitInterval() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(3, 5, 2);
        for (Layer layer : net.layers()) {
            for (Neuron n : layer.neurons()) {
                for (Connection c : n.incomingConnections()) {
                    assertTrue(c.weight() >= 0.0 && c.weight() <= 1.0, "poids hors [0,1] : " + c.weight());
                    assertFalse(Double.isNaN(c.weight()));
                }
            }
        }
    }

    @Test
    void connectionsTargetCorrectSourceAndDestinationLayers() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(3, 5, 2);
        Layer input = net.layers().get(0);
        Layer hidden = net.layers().get(1);
        Layer output = net.layers().get(2);

        for (Neuron h : hidden.neurons()) {
            for (Connection c : h.incomingConnections()) {
                assertTrue(input.neurons().contains(c.source()));
                assertSame(h, c.destination());
            }
            for (Connection c : h.outgoingConnections()) {
                assertSame(h, c.source());
                assertTrue(output.neurons().contains(c.destination()));
            }
        }
    }

    // ---------- Propagation avant (coherence complete) ----------

    @Test
    void outputMatchesIndependentManualRecomputation() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(3, 5, 2));
        double[] input = {0.2, 0.5, 0.9};

        double[] actual = net.predict(input);
        double[] expected = recomputeForward(net, input);

        assertEquals(expected.length, actual.length);
        assertArrayEquals(expected, actual, 1e-9);
    }

    @Test
    void knownSmallCaseWithDefaultWeights() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(2, 1, 1));
        assertArrayEquals(new double[]{0.5}, net.predict(new double[]{1.0, 1.0}), 1e-9);
    }

    @Test
    void exampleThreeFiveTwoWithUnitInputIdentity() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(3, 5, 2));
        double[] out = net.predict(new double[]{1.0, 1.0, 1.0});
        assertEquals(2, out.length);
        assertArrayEquals(new double[]{3.75, 3.75}, out, 1e-9);
    }

    @Test
    void biasAffectsPropagation() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(2, 1, 1);
        net.layers().get(1).neurons().get(0).setBias(0.25);
        trained(net);
        assertArrayEquals(new double[]{0.625}, net.predict(new double[]{1.0, 1.0}), 1e-9);
    }

    @Test
    void weightAffectsPropagation() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(2, 1, 1);
        Neuron hidden = net.layers().get(1).neurons().get(0);
        for (Connection c : hidden.incomingConnections()) {
            if (c.source() == net.inputLayer().neurons().get(0)) {
                c.setWeight(1.0);
            }
        }
        trained(net);
        assertArrayEquals(new double[]{0.75}, net.predict(new double[]{1.0, 1.0}), 1e-9);
    }

    @Test
    void weightZeroBlocksSignal() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(2, 1, 1);
        Neuron hidden = net.layers().get(1).neurons().get(0);
        for (Connection c : hidden.incomingConnections()) {
            c.setWeight(0.0);
        }
        trained(net);
        assertArrayEquals(new double[]{0.0}, net.predict(new double[]{1.0, 1.0}), 1e-9);
    }

    @Test
    void predictIsDeterministic() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(3, 5, 2));
        double[] input = {0.1, 0.2, 0.3};
        assertArrayEquals(net.predict(input), net.predict(input), 1e-9);
    }

    @Test
    void propagationReadsPreviousLayerOutputs() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(2, 2, 1));
        double[] out = net.predict(new double[]{1.0, 0.0});
        assertArrayEquals(new double[]{0.5}, out, 1e-9);
    }

    // ---------- Validation des entrees ----------

    @Test
    void rejectsWrongInputDimension() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(3, 5, 2));
        assertThrows(InvalidInputException.class, () -> net.predict(new double[]{1.0, 2.0}));
        assertThrows(InvalidInputException.class, () -> net.predict(new double[]{1.0, 2.0, 3.0, 4.0}));
        assertThrows(NullPointerException.class, () -> net.predict(null));
    }

    @Test
    void rejectsNonFiniteInput() {
        NeuralNetwork net = trained(NeuralNetwork.fullyConnected(2, 1, 1));
        assertThrows(InvalidInputException.class, () -> net.predict(new double[]{1.0, Double.NaN}));
        assertThrows(InvalidInputException.class, () -> net.predict(new double[]{Double.POSITIVE_INFINITY, 1.0}));
    }

    // ---------- Validation de la construction ----------

    @Test
    void rejectsTooFewLayers() {
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(List.of(new InputLayer("i", 1))));
        assertThrows(IllegalArgumentException.class, () -> NeuralNetwork.fullyConnected(3));
    }

    @Test
    void rejectsBadFirstOrLastLayerType() {
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(List.of(
                new HiddenLayer("h", 1), new OutputLayer("o", 1))));
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(List.of(
                new InputLayer("i", 1), new HiddenLayer("h", 1))));
    }

    @Test
    void rejectsHiddenLayerNotInMiddle() {
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(List.of(
                new InputLayer("i", 1), new OutputLayer("o", 1), new HiddenLayer("h", 1))));
    }

    @Test
    void rejectsNonPositiveSizes() {
        assertThrows(IllegalArgumentException.class, () -> NeuralNetwork.fullyConnected(0, 5, 2));
        assertThrows(IllegalArgumentException.class, () -> NeuralNetwork.fullyConnected(3, 0, 2));
        assertThrows(IllegalArgumentException.class, () -> NeuralNetwork.fullyConnected(3, 5, 0));
    }

    @Test
    void layersAreExposedReadOnly() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(3, 5, 2);
        assertThrows(UnsupportedOperationException.class,
                () -> net.layers().add(new OutputLayer("x", 1)));
    }

    // ---------- Reference independante (recalcul manuel) ----------

    private static double[] recomputeForward(NeuralNetwork net, double[] input) {
        List<Layer> layers = net.layers();
        Map<Neuron, Double> outputs = new IdentityHashMap<>();

        List<Neuron> inputNeurons = layers.get(0).neurons();
        for (int i = 0; i < inputNeurons.size(); i++) {
            outputs.put(inputNeurons.get(i), input[i]);
        }

        for (int li = 1; li < layers.size(); li++) {
            for (Neuron neuron : layers.get(li).neurons()) {
                double sum = neuron.bias();
                for (Connection c : neuron.incomingConnections()) {
                    sum += outputs.get(c.source()) * c.weight();
                }
                outputs.put(neuron, neuron.activation().apply(sum));
            }
        }

        List<Neuron> outNeurons = new ArrayList<>(layers.get(layers.size() - 1).neurons());
        double[] result = new double[outNeurons.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = outputs.get(outNeurons.get(i));
        }
        return result;
    }
}
