package com.example.neuralnetwork.neuron;

import com.example.neuralnetwork.activation.IdentityActivation;
import com.example.neuralnetwork.connection.Connection;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NeuronTest {

    @Test
    void defaultsBiasZeroIdentityAndOutputZero() {
        Neuron n = new Neuron("n");
        assertEquals("n", n.id());
        assertEquals(0.0, n.bias(), 1e-9);
        assertEquals(0.0, n.output(), 1e-9);
        assertInstanceOf(IdentityActivation.class, n.activation());
    }

    @Test
    void weightedSumWithoutIncomingEqualsBias() {
        Neuron n = new Neuron("n", 0.3, new IdentityActivation());
        assertEquals(0.3, n.weightedSum(), 1e-9);
    }

    @Test
    void computesWeightedSumPlusBias() {
        Neuron source1 = new Neuron("s1");
        Neuron source2 = new Neuron("s2");
        Neuron n = new Neuron("n", 0.25, new IdentityActivation());

        source1.setOutput(2.0);
        source2.setOutput(4.0);
        new Connection(source1, n, 0.5); // 2.0 * 0.5 = 1.0
        new Connection(source2, n, 0.1); // 4.0 * 0.1 = 0.4

        // S = 1.0 + 0.4 + b(0.25) = 1.65
        assertEquals(1.65, n.weightedSum(), 1e-9);
    }

    @Test
    void propagateAppliesActivationAndStoresOutput() {
        Neuron source = new Neuron("s");
        Neuron n = new Neuron("n", 1.0, new IdentityActivation());
        source.setOutput(3.0);
        new Connection(source, n, 0.5); // 3.0*0.5 + b(1.0) = 2.5

        double result = n.propagate();
        assertEquals(2.5, result, 1e-9);
        assertEquals(2.5, n.output(), 1e-9);
    }

    @Test
    void usesWeightedSourceOutputsNotRawOutputs() {
        Neuron source = new Neuron("s");
        Neuron n = new Neuron("n");
        source.setOutput(10.0);
        new Connection(source, n, 0.1); // only 1.0 reaches n
        n.propagate();
        assertEquals(1.0, n.output(), 1e-9);
    }

    @Test
    void biasIsConfigurable() {
        Neuron n = new Neuron("n");
        n.setBias(2.0);
        assertEquals(2.0, n.bias(), 1e-9);
        assertEquals(2.0, n.weightedSum(), 1e-9);
    }

    @Test
    void activationIsSwappableStrategy() {
        Neuron n = new Neuron("n");
        n.setActivation(x -> x * 100.0);
        n.setBias(1.0);
        n.propagate();
        assertEquals(100.0, n.output(), 1e-9); // (0 + b=1) * 100
    }

    @Test
    void setOutputDirectly() {
        Neuron n = new Neuron("n");
        n.setOutput(42.0);
        assertEquals(42.0, n.output(), 1e-9);
    }

    @Test
    void connectionsAreExposedReadOnly() {
        Neuron n = new Neuron("n");
        assertThrows(UnsupportedOperationException.class,
                () -> n.incomingConnections().add(new Connection(new Neuron("x"), n, 0.5)));
        assertThrows(UnsupportedOperationException.class,
                () -> n.outgoingConnections().add(new Connection(n, new Neuron("y"), 0.5)));
    }

    @Test
    void rejectsNullArguments() {
        assertThrows(NullPointerException.class, () -> new Neuron(null));
        assertThrows(NullPointerException.class, () -> new Neuron("n", 0.0, null));
        Neuron n = new Neuron("n");
        assertThrows(NullPointerException.class, () -> n.setActivation(null));
    }
}
