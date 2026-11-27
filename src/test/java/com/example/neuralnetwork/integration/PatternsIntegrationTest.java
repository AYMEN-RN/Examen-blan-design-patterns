package com.example.neuralnetwork.integration;

import com.example.neuralnetwork.activation.ActivationFunction;
import com.example.neuralnetwork.activation.LegacyActivationAdapter;
import com.example.neuralnetwork.activation.LegacyStepActivation;
import com.example.neuralnetwork.activation.ReLUActivation;
import com.example.neuralnetwork.activation.SigmoidActivation;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.Layer;
import com.example.neuralnetwork.layer.MonitoringDecorator;
import com.example.neuralnetwork.layer.NormalizationDecorator;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.neuron.Neuron;
import com.example.neuralnetwork.observer.Dashboard;
import com.example.neuralnetwork.observer.NetworkEvent;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests d'integration des patterns "hors Spring" : State + Observer,
 * Decorator + propagation, Strategy + Adapter + Neuron.
 */
class PatternsIntegrationTest {

    private static final double[][] INPUTS = {{1.0, 0.0}, {0.0, 1.0}};
    private static final double[][] TARGETS = {{1.0}, {0.0}};

    // ---------- State + Observer ----------

    @Test
    void stateTransitionsNotifyDashboardAndPredictRequiresTrainedState() {
        NeuralNetwork network = NeuralNetwork.fullyConnected(2, 2, 1);
        Dashboard dashboard = new Dashboard();
        network.subscribe(dashboard);

        assertEquals(NetworkStateType.CONSTRUCTION, network.stateType());
        assertThrows(InvalidNetworkStateException.class,
                () -> network.predict(new double[]{1.0, 0.0}));
        assertEquals(0, dashboard.eventCount(),
                "un refus de predict ne doit pas produire d'evenement d'etat");

        network.train(INPUTS, TARGETS);

        assertEquals(NetworkStateType.TRAINED, network.stateType());
        assertEquals(2, dashboard.eventCount());
        List<NetworkEvent> events = dashboard.history();
        assertEquals(NetworkStateType.CONSTRUCTION, events.get(0).previous());
        assertEquals(NetworkStateType.TRAINING, events.get(0).current());
        assertEquals(NetworkStateType.TRAINING, events.get(1).previous());
        assertEquals(NetworkStateType.TRAINED, events.get(1).current());
        assertEquals(1L, events.get(0).sequence());
        assertEquals(2L, events.get(1).sequence());
        assertTrue(dashboard.report().contains("CONSTRUCTION -> TRAINING"));
        assertTrue(dashboard.report().contains("TRAINING -> TRAINED"));

        assertDoesNotThrow(() -> network.predict(new double[]{1.0, 0.0}));
    }

    // ---------- Decorator + propagation ----------

    @Test
    void decoratorsApplyDuringRealPropagationWithoutBreakingWiring() {
        InputLayer input = new InputLayer("input", 2);
        HiddenLayer hidden = new HiddenLayer("hidden", 3, new SigmoidActivation());
        OutputLayer output = new OutputLayer("output", 1, new SigmoidActivation());
        MonitoringDecorator monitor = new MonitoringDecorator(new NormalizationDecorator(hidden));

        NeuralNetwork network = new NeuralNetwork(List.of(input, monitor, output));

        // Le decorateur expose exactement les neurones de la couche decoree :
        // les connexions posees sur ces neurones restent valides.
        assertSame(hidden.neurons().get(0), monitor.neurons().get(0));
        assertSame(hidden.neurons().get(1), monitor.neurons().get(1));
        assertSame(hidden.neurons().get(2), monitor.neurons().get(2));
        assertSame(hidden.neurons().get(0),
                ((NormalizationDecorator) monitor.delegate()).neurons().get(0));
        for (Neuron source : input.neurons()) {
            assertEquals(3, source.outgoingConnections().size(),
                    "chaque entree doit rester connectee aux 3 neurones caches");
        }

        network.train(INPUTS, TARGETS);
        double[] prediction = network.predict(new double[]{0.2, 0.5});

        assertEquals(1, prediction.length);
        assertEquals(1, monitor.forwardCalls(), "un predict = un forward de la couche cachee");

        double[] observed = monitor.lastOutputs().orElseThrow();
        assertArrayEquals(hidden.outputs(), observed, 1e-12,
                "le monitoring doit voir les sorties normalisees ecrites dans les neurones");
        double norm = 0.0;
        for (double value : observed) {
            norm = Math.hypot(norm, value);
        }
        assertEquals(1.0, norm, 1e-12, "la couche cachee doit etre normalisee L2");
    }

    // ---------- Strategy + Adapter + Neuron ----------

    @Test
    void neuronUsesInterchangeableStrategiesAndLegacyAdapter() {
        ActivationFunction legacy = new LegacyActivationAdapter(new LegacyStepActivation());
        Neuron neuron = new Neuron("legacy-neuron", 0.25, legacy);

        assertEquals(1.0, neuron.propagate(), 1e-12, "step(0.25) = 1");

        neuron.setBias(-1.0);
        assertEquals(0.0, neuron.propagate(), 1e-12, "step(-1) = 0");

        neuron.setActivation(new SigmoidActivation());
        assertEquals(1.0 / (1.0 + Math.exp(1.0)), neuron.propagate(), 1e-12);

        neuron.setActivation(new ReLUActivation());
        assertEquals(0.0, neuron.propagate(), 1e-12, "ReLU(-1) = 0");

        neuron.setBias(2.0);
        assertEquals(2.0, neuron.propagate(), 1e-12, "ReLU(2) = 2");
    }

    @Test
    void adaptedLegacyActivationParticipatesInNetworkPropagation() {
        NeuralNetwork network = NeuralNetwork.fullyConnected(1, 1, 1);
        Neuron hidden = network.layers().get(1).neurons().get(0);
        hidden.setActivation(new LegacyActivationAdapter(new LegacyStepActivation()));

        network.train(new double[][]{{1.0}}, new double[][]{{0.0}});

        // Poids par defaut 0.5 : entree 1.0 -> somme 0.5 -> step = 1.0
        // Sortie identite : 1.0 * 0.5 = 0.5
        assertArrayEquals(new double[]{0.5}, network.predict(new double[]{1.0}), 1e-12);
    }

    @Test
    void decoratedLayerRemainsATrueLayerContract() {
        HiddenLayer hidden = new HiddenLayer("hidden", 2, new SigmoidActivation());
        Layer decorated = new MonitoringDecorator(new NormalizationDecorator(hidden));

        assertEquals("hidden", decorated.name());
        assertEquals(2, decorated.size());
        assertSame(hidden.neurons().get(0), decorated.neurons().get(0));
        assertSame(hidden.neurons().get(1), decorated.neurons().get(1));
        assertArrayEquals(hidden.outputs(), decorated.outputs(), 1e-12);
    }
}
