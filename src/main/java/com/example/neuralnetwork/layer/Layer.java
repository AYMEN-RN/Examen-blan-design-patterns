package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.neuron.Neuron;

import java.util.List;

/**
 * Couche du reseau (abstraction).
 *
 * <p>Permet d'ajouter dynamiquement des fonctionnalites sans modifier les
 * classes concretes via le pattern <b>Decorator</b> (Phase 6) : un
 * {@code LayerDecorator} implementera {@code Layer} et deleguera au composant
 * decore. Comme les connexions sont posees sur les {@link Neuron}s (et non sur
 * la couche), un decorateur qui delegue {@link #neurons()} ne casse ni le
 * cablage ni la propagation.
 */
public interface Layer {

    /** @return nom de la couche */
    String name();

    /** @return nombre de neurones */
    int size();

    /** @return neurones de la couche (liste lecture seule, meme instance sous-jacente) */
    List<Neuron> neurons();

    /** @return sorties courantes des neurones (tableau copie) */
    double[] outputs();

    /**
     * Propagation avant : calcule les sorties de la couche a partir des
     * connexions entrantes (ou des entrees fournies pour la couche d'entree).
     *
     * @return sorties de la couche (tableau copie)
     */
    double[] forward();
}
