package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Base du pattern Decorator : delegation complete du contrat {@link Layer},
 * preservation des neurones (donc des connexions), empilement.
 */
class LayerDecoratorTest {

    @Test
    void delegatesAllLayerMethods() {
        HiddenLayer hidden = new HiddenLayer("h", 3);
        hidden.neurons().get(0).setBias(1.5);
        LayerDecorator decorator = new LayerDecorator(hidden) {
        };

        assertEquals("h", decorator.name());
        assertEquals(3, decorator.size());
        assertSame(hidden, decorator.delegate());
        assertArrayEquals(hidden.outputs(), decorator.outputs(), 1e-12);
        assertArrayEquals(hidden.forward(), decorator.forward(), 1e-12);
    }

    @Test
    void neuronsAreTheSameInstancesAsDecoratedLayer() {
        HiddenLayer hidden = new HiddenLayer("h", 4);
        LayerDecorator decorator = new LayerDecorator(hidden) {
        };

        List<Neuron> decorated = decorator.neurons();
        List<Neuron> original = hidden.neurons();
        assertEquals(original.size(), decorated.size());
        for (int i = 0; i < original.size(); i++) {
            assertSame(original.get(i), decorated.get(i),
                    "le decorateur doit exposer les memes neurones (connexions preservees)");
        }
    }

    @Test
    void delegationIsLive() {
        HiddenLayer hidden = new HiddenLayer("h", 1);
        LayerDecorator decorator = new LayerDecorator(hidden) {
        };

        hidden.neurons().get(0).setBias(2.0);
        assertArrayEquals(new double[]{2.0}, decorator.forward(), 1e-12);

        decorator.neurons().get(0).setBias(5.0);
        assertArrayEquals(new double[]{5.0}, hidden.forward(), 1e-12);
    }

    @Test
    void rejectsNullDelegate() {
        assertThrows(NullPointerException.class, () -> new LayerDecorator(null) {
        });
    }

    @Test
    void decoratorCanWrapAnotherDecorator() {
        HiddenLayer hidden = new HiddenLayer("h", 2);
        Layer decorated = new MonitoringDecorator(new NormalizationDecorator(hidden));

        assertEquals("h", decorated.name());
        assertEquals(2, decorated.size());
        assertSame(hidden.neurons().get(0), decorated.neurons().get(0));
        assertSame(hidden.neurons().get(1), decorated.neurons().get(1));
    }
}
