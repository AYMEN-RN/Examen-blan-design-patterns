package com.example.neuralnetwork.model;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.Layer;
import com.example.neuralnetwork.layer.MonitoringDecorator;
import com.example.neuralnetwork.layer.NormalizationDecorator;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.neuron.Neuron;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Integration des decorateurs dans un {@link NeuralNetwork} complet :
 * validation des couches decorees, preservation des connexions, effet reel de
 * la normalisation sur la propagation aval, monitoring, empilement, etats.
 */
class DecoratorIntegrationTest {

    private static final double UNIT = Math.sqrt(0.5);

    private static NeuralNetwork net2_2_1(Layer hidden) {
        return new NeuralNetwork(List.of(
                new InputLayer("in", 2),
                hidden,
                new OutputLayer("out", 1)));
    }

    /** Entrainement no-op (Phase 4) pour autoriser predict. */
    private static void train(NeuralNetwork net) {
        net.train(
                new double[][]{new double[net.inputLayer().size()]},
                new double[][]{new double[net.outputLayer().size()]});
    }

    private static long totalConnections(NeuralNetwork net) {
        return net.layers().stream()
                .flatMap(layer -> layer.neurons().stream())
                .mapToLong(neuron -> neuron.incomingConnections().size())
                .sum();
    }

    @Test
    void acceptsDecoratedHiddenLayerAndPreservesConnections() {
        HiddenLayer hidden = new HiddenLayer("h", 2);
        Layer decorated = new MonitoringDecorator(new NormalizationDecorator(hidden));

        NeuralNetwork net = net2_2_1(decorated);

        assertSame(decorated, net.layers().get(1));
        assertEquals(6, totalConnections(net), "2x2 entrees cachees + 2x1 sorties = 6 connexions");

        List<Neuron> decoratedNeurons = net.layers().get(1).neurons();
        for (int i = 0; i < hidden.neurons().size(); i++) {
            Neuron neuron = hidden.neurons().get(i);
            assertEquals(2, neuron.incomingConnections().size());
            assertEquals(1, neuron.outgoingConnections().size());
            assertSame(neuron, decoratedNeurons.get(i),
                    "le decorateur expose exactement les neurones de la couche decoree");
        }

        for (Connection connection : net.outputLayer().neurons().get(0).incomingConnections()) {
            assertTrue(hidden.neurons().contains(connection.source()),
                    "les connexions de sortie pointent toujours vers les neurones decores");
        }
    }

    @Test
    void normalizationChangesDownstreamPropagation() {
        NeuralNetwork plain = net2_2_1(new HiddenLayer("plain", 2));
        train(plain);
        assertArrayEquals(new double[]{1.0}, plain.predict(new double[]{1.0, 1.0}), 1e-12);

        HiddenLayer hidden = new HiddenLayer("normalized", 2);
        NeuralNetwork normalized = net2_2_1(new NormalizationDecorator(hidden));
        train(normalized);

        assertArrayEquals(new double[]{UNIT}, normalized.predict(new double[]{1.0, 1.0}), 1e-12,
                "la couche suivante doit lire les sorties normalisees");
        assertArrayEquals(new double[]{UNIT, UNIT}, hidden.outputs(), 1e-12);
    }

    @Test
    void stackedDecoratorsPreservePropagationAndMonitoring() {
        HiddenLayer hidden = new HiddenLayer("h", 2);
        MonitoringDecorator monitor = new MonitoringDecorator(new NormalizationDecorator(hidden));
        NeuralNetwork net = net2_2_1(monitor);
        train(net);

        double[] out = net.predict(new double[]{1.0, 1.0});

        assertArrayEquals(new double[]{UNIT}, out, 1e-12);
        assertEquals(1, monitor.forwardCalls());
        assertArrayEquals(new double[]{UNIT, UNIT}, monitor.lastOutputs().orElseThrow(), 1e-12);
    }

    @Test
    void monitoringCountsOneForwardPerPrediction() {
        MonitoringDecorator monitor = new MonitoringDecorator(new HiddenLayer("h", 2));
        NeuralNetwork net = net2_2_1(monitor);
        train(net);

        net.predict(new double[]{1.0, 1.0});
        net.predict(new double[]{0.0, 1.0});

        assertEquals(2, monitor.forwardCalls());
    }

    @Test
    void decoratedInputLayerIsSupported() {
        InputLayer input = new InputLayer("in", 2);
        HiddenLayer hidden = new HiddenLayer("h", 2);
        OutputLayer output = new OutputLayer("out", 1);
        NeuralNetwork net = new NeuralNetwork(List.of(
                new NormalizationDecorator(input), hidden, output));

        assertSame(input, net.inputLayer(), "inputLayer() remonte au composant reel");
        assertEquals(2, net.inputLayer().size());
        train(net);

        assertArrayEquals(new double[]{0.7}, net.predict(new double[]{3.0, 4.0}), 1e-12);
        assertArrayEquals(new double[]{0.6, 0.8}, input.outputs(), 1e-12,
                "les entrees normalisees sont celles propagees");
    }

    @Test
    void decoratedOutputLayerIsSupported() {
        InputLayer input = new InputLayer("in", 2);
        HiddenLayer hidden = new HiddenLayer("h", 2);
        OutputLayer output = new OutputLayer("out", 2);
        NeuralNetwork net = new NeuralNetwork(List.of(
                input, hidden, new NormalizationDecorator(output)));

        assertSame(output, net.outputLayer());
        train(net);

        assertArrayEquals(new double[]{UNIT, UNIT}, net.predict(new double[]{1.0, 1.0}), 1e-12,
                "la sortie finale du reseau est normalisee");
    }

    @Test
    void decoratedLayerStillValidatedByPosition() {
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(List.of(
                new NormalizationDecorator(new HiddenLayer("h", 1)),
                new OutputLayer("out", 1))), "une couche d'entree decoree doit rester une InputLayer");
    }

    @Test
    void stateRestrictionsRemainWithDecorators() {
        NeuralNetwork net = net2_2_1(new MonitoringDecorator(new HiddenLayer("h", 2)));

        assertThrows(InvalidNetworkStateException.class,
                () -> net.predict(new double[]{1.0, 1.0}));

        train(net);

        assertEquals(NetworkStateType.TRAINED, net.stateType());
        assertDoesNotThrow(() -> net.predict(new double[]{1.0, 1.0}));
    }

    @Test
    void decoratorsDoNotChangeLayerMetadata() {
        HiddenLayer hidden = new HiddenLayer("h", 3);
        Layer decorated = new MonitoringDecorator(new NormalizationDecorator(hidden));

        assertEquals("h", decorated.name());
        assertEquals(3, decorated.size());
        assertEquals(hidden.neurons().size(), decorated.neurons().size());
    }
}
