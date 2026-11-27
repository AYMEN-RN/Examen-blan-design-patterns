package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.neuron.Neuron;

import java.util.List;
import java.util.Objects;

/**
 * Pattern <b>Decorator</b> : base des decorateurs de {@link Layer}.
 *
 * <p>Contient une reference vers un composant {@link Layer} et <b>delegue
 * toutes les methodes</b> du contrat. Les sous-classes ne surchargent que le
 * comportement a enrichir (typiquement {@link #forward()}).
 *
 * <p><b>Connexions preservees :</b> {@link #neurons()} renvoie la <b>meme
 * liste de neurones</b> que la couche decoree (pas de copie, pas de nouveaux
 * neurones). Comme les {@link com.example.neuralnetwork.connection.Connection}s
 * sont portees par les neurones, le cablage du reseau reste intact quel que
 * soit l'empilement de decorateurs.
 */
public abstract class LayerDecorator implements Layer {

    private final Layer delegate;

    /**
     * @param delegate couche decoree (non null)
     * @throws NullPointerException si {@code delegate} est null
     */
    protected LayerDecorator(Layer delegate) {
        this.delegate = Objects.requireNonNull(delegate, "delegate ne peut pas etre null");
    }

    /** @return couche decoree (composant interne) */
    public Layer delegate() {
        return delegate;
    }

    @Override
    public String name() {
        return delegate.name();
    }

    @Override
    public int size() {
        return delegate.size();
    }

    @Override
    public List<Neuron> neurons() {
        return delegate.neurons();
    }

    @Override
    public double[] outputs() {
        return delegate.outputs();
    }

    @Override
    public double[] forward() {
        return delegate.forward();
    }

    @Override
    public String toString() {
        return getClass().getSimpleName() + "{delegate=" + delegate + "}";
    }
}
