package com.example.neuralnetwork.connection;

import com.example.neuralnetwork.exception.InvalidWeightException;
import com.example.neuralnetwork.exception.NeuralNetworkException;
import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ConnectionTest {

    @Test
    void keepsSourceDestinationAndWeight() {
        Neuron source = new Neuron("s");
        Neuron destination = new Neuron("d");
        Connection c = new Connection(source, destination, 0.7);

        assertSame(source, c.source());
        assertSame(destination, c.destination());
        assertEquals(0.7, c.weight(), 1e-9);
    }

    @Test
    void registersItselfOnSourceAndDestination() {
        Neuron source = new Neuron("s");
        Neuron destination = new Neuron("d");
        Connection c = new Connection(source, destination, 0.5);

        assertTrue(source.outgoingConnections().contains(c));
        assertTrue(destination.incomingConnections().contains(c));
        assertEquals(1, source.outgoingConnections().size());
        assertEquals(1, destination.incomingConnections().size());
    }

    @Test
    void acceptsBoundaryWeightsZeroAndOne() {
        Neuron s = new Neuron("s");
        Neuron d = new Neuron("d");
        Connection c = new Connection(s, d, 0.0);
        assertEquals(0.0, c.weight(), 1e-9);
        c.setWeight(1.0);
        assertEquals(1.0, c.weight(), 1e-9);
    }

    @Test
    void rejectsWeightBelowZero() {
        Neuron s = new Neuron("s");
        Neuron d = new Neuron("d");
        assertThrows(InvalidWeightException.class, () -> new Connection(s, d, -0.01));
    }

    @Test
    void rejectsWeightAboveOne() {
        Neuron s = new Neuron("s");
        Neuron d = new Neuron("d");
        assertThrows(InvalidWeightException.class, () -> new Connection(s, d, 1.01));
    }

    @Test
    void rejectsNonFiniteWeights() {
        Neuron s = new Neuron("s");
        Neuron d = new Neuron("d");
        assertThrows(InvalidWeightException.class, () -> new Connection(s, d, Double.NaN));
        assertThrows(InvalidWeightException.class, () -> new Connection(s, d, Double.POSITIVE_INFINITY));
        assertThrows(InvalidWeightException.class, () -> new Connection(s, d, Double.NEGATIVE_INFINITY));
    }

    @Test
    void rejectsInvalidWeightOnSet() {
        Connection c = new Connection(new Neuron("s"), new Neuron("d"), 0.5);
        assertThrows(InvalidWeightException.class, () -> c.setWeight(-1.0));
        assertThrows(InvalidWeightException.class, () -> c.setWeight(2.0));
        assertThrows(InvalidWeightException.class, () -> c.setWeight(Double.NaN));
    }

    @Test
    void invalidWeightIsNeuralNetworkException() {
        assertTrue(NeuralNetworkException.class.isAssignableFrom(InvalidWeightException.class));
    }

    @Test
    void rejectsNullEndpoints() {
        Neuron n = new Neuron("n");
        assertThrows(NullPointerException.class, () -> new Connection(null, n, 0.5));
        assertThrows(NullPointerException.class, () -> new Connection(n, null, 0.5));
    }
}
